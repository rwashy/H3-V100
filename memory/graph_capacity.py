"""Acquire graph-owned QKV before budgeting the remaining attention peak.

Only live tensors supplied to the executor earn capacity credit. Graph physical
bytes and historical peaks never count as free space. Credits die with this
one attention call; no graph storage escapes a block allocation scope.
"""
import sys
import threading
from dataclasses import replace
import torch
from ..multigpu.dual_runtime import DualAdaptiveAdmission, torch_device_memory
from .graph_workspace import AcquiredQKV, acquire_secondary, release_secondary


def active_primary_graph(device):
    if torch.cuda.get_allocator_backend() != 'cudaMallocAsync':
        return None
    try:
        import comfy.model_prefetch as prefetch
    except ImportError:
        return None
    graph = prefetch.MALLOC_GRAPHS.get(threading.get_ident())
    if graph is None or not getattr(graph, '_comfy_active', False):
        return None
    owner = getattr(getattr(graph, '_stream', None), 'device', None)
    if owner != device:
        raise RuntimeError('H3 allocation graph belongs to another device')
    return graph


def _trim_secondary_cache(index):
    # Called only on the secondary owner, between completed attention calls.
    # Never infer capacity from its cached-byte total: remeasure after trimming.
    with torch.cuda.device(index):
        torch.cuda.empty_cache()


def _candidate_heads(total, minimum):
    """Order the legal splits by balance before applying live constraints.

    The preliminary planner has no credit for graph-reusable QKV. Its chosen
    split therefore cannot define the feasible set of this acquired planner.
    A measured shortfall subsequently prunes the overloaded side.
    """
    return sorted(range(minimum, total-minimum+1),
                  key=lambda heads: (max(heads, total-heads), heads))


def smaller_windows(runtime, tokens, req, admission):
    """Reuse the acquired pair. No new tensors or graph allocations during planning.

    Weighted SOL and Flash both consume the exact-range iterator. The legacy
    SOL stream owns its own chunk size. It must keep its original contract.
    """
    if (admission.enabled or req.get('sol_route') or not req.get('attention_qkv_preallocated')
            or admission.reason != 'no-two-device-capacity'):
        return admission, req
    current = (req['query_chunk'], req.get('audio_query_chunk', 512))
    # Preserve full audio K/V traversal and each key tile's accumulation order.
    # Only split independent queries. Keep QKV GEMMs at their usual size until
    # the query window itself becomes smaller than the projection tile.
    # Preserve the grouped 2048-row video readout and overlapped return for
    # light pressure. Only narrow video when the audio tiles cannot cover it.
    attempts = ((current[0], 256), (current[0], 128), (1536, 128),
                (1024, 128), (768, 128), (512, 128))
    last = admission
    tried = {current}
    for rows, audio in attempts:
        if not req.get('audio_rows'):
            audio = current[1]
        if rows > current[0] or audio > current[1] or (rows,audio) in tried:
            continue
        tried.add((rows,audio))
        trial = dict(req, query_chunk=rows, audio_query_chunk=audio)
        last = runtime.prepare(tokens, **trial)
        if last.enabled:
            return last, trial
        if last.reason != 'no-two-device-capacity':
            break
    # Keep the original request for any new split. A failed trial may
    # guide direction but is never handed to the executor as a lease.
    return last, req


def _trim_for_projection(device, options, plan, owned_bytes, elements):
    """Offer the first admitted graph extra cast space from idle cache only.

    Growing the graph while preparing QKV may consume the remaining margin
    before the FP8 readout checks driver-visible memory. Never count cached
    bytes as free, evict weights, or make the optional fast path a requirement.
    """
    from . import runtime_memory as memory
    from ..quantization.fp8_output_projection import graph_projection_hint
    state = options.get(memory.RUNTIME_KEY)
    if state is None or state.get('projection_cache_checked'):
        return False
    hint = graph_projection_hint(options, elements)
    if not hint:
        return False
    state['projection_cache_checked'] = True
    if plan.primary_margin_bytes >= hint:
        return False
    target = max(0, plan.primary_required_bytes + plan.primary_reserve_bytes - owned_bytes) + hint
    snap = memory.memory_snapshot(device)
    missing = target - snap['free_bytes']
    if missing <= 0 or missing > snap['reclaimable_bytes']:
        return False
    result = memory.request_cuda_headroom(
        device, options, reason='fp8-graph-projection-cache',
        required_free_bytes=target, snapshot=snap,
        demand_bypass_cooldown=False, allow_vbar_release=False, preserve_overlap=True)
    return result['performed']


def _prefer_pageable(state, admission, size, owned_primary, owned_secondary):
    """Recheck a new slot after real QKV allocation, before any host pin."""
    host = admission.host
    if sys.platform == 'win32':
        # WDDM allocations can lower system commit headroom even when
        # physical RAM is plentiful. Only charge the unpaid part of the plan
        # against commit. Do not charge device reserves or live QKV twice.
        from . import host_budget
        live = host_budget.memory()
        if live is None:
            return True
        plan = admission.attention
        unpaid = (max(0, plan.primary_required_bytes - owned_primary)
                  + max(0, plan.secondary_required_bytes - owned_secondary))
        pool = state._pool.allocated_bytes if state._pool is not None else 0
        available = min(host.available_bytes, live.available + pool,
                        max(0, live.commit_free - unpaid) + pool)
        host = replace(host, available_bytes=available)
    return not host.fits_residual_pin(size, staging=admission.staging)


def acquire(state, primary, tokens, hidden, head_dim, options, requirements):
    from .runtime_memory import request_cuda_headroom
    from ..quantization import fp8_shards
    fp8_shards.guard(acquiring=True)
    initial = state._select_admission(primary, tokens, hidden, **requirements)
    old_runtime, old_admission, reason = initial
    if old_runtime is None:
        return initial, None, requirements
    secondary = old_runtime.secondary_index
    if head_dim != 128 or hidden != 5376:
        raise RuntimeError('H3 acquired-workspace planner requires validated geometry')
    device = torch.device('cuda', primary)
    total_heads = 56
    minimum = int(requirements['attention_minimum_heads'])
    # Prefer balanced work. Once a measured deficit excludes a direction,
    # do not grow that shard. Each split still needs live GPU/RAM checks.
    candidates = _candidate_heads(total_heads, minimum)
    from ..multigpu.dual_time_balance import preferred_heads
    timed_preference=preferred_heads(total_heads,minimum,requirements.get('attention_cost_ms_per_head'),requirements.get('attention_cost_ms_fixed'))
    soft = requirements.get('attention_preferred_heads')
    if soft in candidates:
        timed_preference = soft
    if timed_preference in candidates:
        candidates.remove(timed_preference)
        candidates.insert(0, timed_preference)
    else:
        timed_preference = None
    if requirements.get('attention_primary_heads') is not None:
        candidates=[int(requirements['attention_primary_heads'])];timed_preference=None
    trimmed_secondary = False
    low, high = minimum, total_heads - minimum
    for candidate_index, heads in enumerate(candidates):
        if not low <= heads <= high:
            continue
        timed_probe=timed_preference is not None and candidate_index==0 and heads != total_heads//2
        req = dict(requirements, attention_primary_heads=heads,
                   attention_qkv_preallocated=True)
        def potential_snapshot(index):
            memory = torch_device_memory(index)
            # Only reject impossible physical geometry/RAM here. Both devices'
            # QKV will actually be acquired before admitting any computation.
            return replace(memory, free_bytes=memory.total_bytes)
        potential_runtime = DualAdaptiveAdmission(primary, secondary,
            gpu_snapshot=potential_snapshot, host_snapshot=state._host_snapshot,
            performance_floor_tokens=state.performance_floor_tokens)
        potential = potential_runtime.prepare(tokens, **req)
        if not potential.enabled:
            potential, req = smaller_windows(potential_runtime, tokens, req, potential)
            if not potential.enabled:
                continue
        required = potential.attention.primary_required_bytes + potential.attention.primary_reserve_bytes
        qkv = None
        try:
            qkv = tuple(torch.empty((1, heads, tokens, head_dim),
                                   dtype=torch.float16, device=device) for _ in range(3))
        except torch.cuda.OutOfMemoryError:
            pass
        if qkv is None:
            if timed_probe:
                high = min(high, heads-1)
                continue
            request_cuda_headroom(device, options, reason='dual-graph-qkv',
                required_free_bytes=required, minimum_reclaimable_mib=0,
                honor_cooldown=False, allow_vbar_release=True)
            try:
                qkv = tuple(torch.empty((1, heads, tokens, head_dim),
                                       dtype=torch.float16, device=device) for _ in range(3))
            except torch.cuda.OutOfMemoryError:
                high = min(high, heads-1)
                continue
        secondary_owner = None
        transferred = False
        try:
            secondary_owner = acquire_secondary(state, secondary, total_heads-heads, tokens, head_dim)
            if secondary_owner is None and fp8_shards.release_for_workspace():
                secondary_owner = acquire_secondary(state, secondary, total_heads-heads, tokens, head_dim)
            if secondary_owner is None and not trimmed_secondary and not timed_probe:
                state._graph_executor.submit(_trim_secondary_cache, secondary).result()
                trimmed_secondary = True
                secondary_owner = acquire_secondary(state, secondary, total_heads-heads, tokens, head_dim)
            if secondary_owner is None:
                low = max(low, heads+1)
                continue
            owned_bytes = sum(t.numel() * t.element_size() for t in qkv)
            secondary_bytes = secondary_owner.nbytes
            input_bytes = 0
            def owned_snapshot(index, primary_credit=owned_bytes, secondary_credit=secondary_bytes):
                memory = torch_device_memory(index)
                credit = primary_credit if index == primary else secondary_credit
                return replace(memory, free_bytes=min(memory.total_bytes, memory.free_bytes + credit))
            runtime = DualAdaptiveAdmission(primary, secondary,
                gpu_snapshot=owned_snapshot, host_snapshot=state._host_snapshot,
                performance_floor_tokens=state.performance_floor_tokens)
            admission = runtime.prepare(tokens, **req)
            # The worker pool may still own last block's input. Only credit
            # storage we actually reacquire, then recheck the unchanged plan.
            if (not admission.enabled and not req.get('sol_route')
                    and req.get('attention_residual_backup_bytes', 0) > 0
                    and admission.attention.primary_margin_bytes >= 0
                    and -tokens * hidden * 2 <= admission.attention.secondary_margin_bytes < 0):
                actual = state._graph_executor.submit(secondary_owner.reserve_input, hidden).result()
                if actual:
                    input_bytes = actual
                    def including_input(index, credit=secondary_bytes + actual, original=owned_snapshot):
                        return original(index, secondary_credit=credit)
                    runtime = DualAdaptiveAdmission(primary, secondary,
                        gpu_snapshot=including_input, host_snapshot=state._host_snapshot,
                        performance_floor_tokens=state.performance_floor_tokens)
                    admission = runtime.prepare(tokens, **req)
            if (not admission.enabled and admission.attention.secondary_margin_bytes < 0
                    and fp8_shards.release_for_workspace(-admission.attention.secondary_margin_bytes,
                                                         admission.secondary.total_bytes)):
                admission = runtime.prepare(tokens, **req)
                # A released tensor need not become driver-visible memory.
                if (not admission.enabled and admission.attention.secondary_margin_bytes < 0
                        and fp8_shards.release_for_workspace()):
                    admission = runtime.prepare(tokens, **req)
            if not admission.enabled and admission.attention.secondary_margin_bytes < 0 and not trimmed_secondary and not timed_probe:
                state._graph_executor.submit(_trim_secondary_cache, secondary).result()
                trimmed_secondary = True
                admission = runtime.prepare(tokens, **req)
            if not admission.enabled and admission.attention.primary_margin_bytes < 0 and not timed_probe:
                request_cuda_headroom(device, options, reason='dual-graph-remainder',
                    required_free_bytes=max(0, required-owned_bytes),
                    minimum_reclaimable_mib=0, honor_cooldown=False,
                    allow_vbar_release=True)
                admission = runtime.prepare(tokens, **req)
            if not admission.enabled:
                admission, req = smaller_windows(runtime, tokens, req, admission)
            if admission.enabled and _trim_for_projection(
                    device, options, admission.attention, owned_bytes, hidden * heads * head_dim):
                # Revalidate both devices and host staging against actual free bytes.
                admission = runtime.prepare(tokens, **req)
            size = req.get('attention_residual_backup_bytes', 0)
            if (size and not req.get('attention_pageable_backup')
                    and state.active_residual_checkpoint is None
                    and not getattr(state._transient_local, 'pending_residual', 0)
                    and (admission.reason == 'insufficient-host-staging'
                         or (admission.enabled and _prefer_pageable(
                             state, admission, size, owned_bytes, secondary_bytes + input_bytes)))):
                # Reuse both acquired shards and the fixed split. Revalidate
                # the ordinary backup and the pinned transfer pool together.
                req = dict(req, attention_pageable_backup=True)
                admission = runtime.prepare(tokens, **req)
            if admission.enabled:
                result = AcquiredQKV(qkv, secondary_owner)
                transferred = True
                return (runtime, admission, None), result, req
            if admission.reason == 'no-two-device-capacity':
                # Never grow a failed shard. A wider speculative allocation
                # can stay in the active graph long after the probe returns.
                if admission.attention.primary_margin_bytes < 0:
                    high = min(high, heads-1)
                if admission.attention.secondary_margin_bytes < 0:
                    low = max(low, heads+1)
            elif admission.reason == 'insufficient-host-staging':
                # Staging grows with the secondary shard.
                low = max(low, heads+1)
        finally:
            if not transferred:
                release_secondary(state, secondary_owner)
            del qkv
    # No allocation-backed plan fitted. Caller retains its normal safe fallback.
    return (old_runtime, replace(old_admission, enabled=False,
            reason='graph-workspace-unavailable'), reason), None, requirements
