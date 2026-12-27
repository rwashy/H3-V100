"""Bounded-memory execution for explicitly validated token-wise modules."""
import logging
import math
import sys
import types
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import torch
from ..native import io_native
from ..native import mlp_native
from ..quantization import grouped_mlp
from ..memory.native_dynamic_vbar import CONTROLLER_KEY
from ..memory.phase_allocation import allocate_with_recovery
from ..memory.cast_failure_cleanup import owned_casts
from ..memory.runtime_memory import _runtime_state, RUNTIME_KEY, memory_snapshot, request_cuda_headroom
from ..quantization.weight_profile import FP8_E4M3_PROFILE, WINDOWED_VIDEO_PROFILES, weight_profile_from_options
LOGGER = logging.getLogger('V100TokenChunking')
PATCH_MARKER = '_v100_tokenwise_chunking'
ORIGINAL_FORWARD_ATTR = '_v100_tokenwise_original_forward'
OPTION_KEY = 'v100_mlp_chunk_tokens'
ADAPTIVE_KEY = 'v100_mlp_adaptive'
BOUNDED_FULL_KEY = 'v100_mlp_bounded_full'
INSIDE_TILED_BLOCK = ContextVar('h3_mlp_inside_tiled_block', default=False)
CACHE_TRIM_KEY = 'v100_mlp_cache_trim'
CACHE_TRIM_THRESHOLD_KEY = 'v100_mlp_cache_trim_threshold_mb'
QKV_CHUNKING_KEY = 'v100_h3_qkv_chunking'
QKV_CHUNK_TOKENS_KEY = 'v100_h3_qkv_chunk_tokens'
QKV_CHUNK_THRESHOLD_KEY = 'v100_h3_qkv_chunk_threshold'
QKV_CACHE_TRIM_THRESHOLD_KEY = 'v100_h3_qkv_cache_trim_threshold_mb'
EXPERIMENTAL_FP16_KEY = 'v100_h3_experimental_fp16_linear'
SCALED_FP16_SWIGLU_KEY = 'v100_h3_scaled_fp16_swiglu'
_SWIGLU_BRANCH_SCALE = 16.0
# Keep FC2 at the same /256 scale as the FP32 SwiGLU path before its FP16 output.
_SWIGLU_FC2_SCALE = 16.0
CONTROLLER_ATTR = '_h3_v100_dynamic_vbar_policy'
_UPGRADE_STABLE_CALLS = 3
_UPGRADE_BUDGET_MARGIN_TOKENS = 1024
_NATIVE_CHUNK_CAP = 8448
_MLP_WEIGHT_PAIR_DRIVER_FLOOR_MIB = 1024
_FP8_MLP_WEIGHT_PAIR_SAFETY_RATIO = 1.1
_weight_pair_fallback_reported = set()
MLP_STEP_EPOCH_KEY = 'v100_h3_mlp_step_epoch'
MLP_STEP_FREEZE_KEY = 'v100_h3_mlp_step_freezes'

class _WeightPairUnsupported(TypeError):
    pass

def _unwrap_our_forward(value):
    """Return the clean callable beneath any previous copy of our wrapper."""
    current = value
    seen = set()
    while current is not None:
        function = getattr(current, '__func__', current)
        if not getattr(function, PATCH_MARKER, False):
            return current
        identity = id(function)
        if identity in seen:
            raise RuntimeError('H3 MLP chunking detected a cyclic V100 wrapper chain.')
        seen.add(identity)
        current = getattr(function, ORIGINAL_FORWARD_ATTR, None)
    raise RuntimeError('H3 MLP chunking could not recover its original forward.')

def _call_mlp(module, original_forward, x, transformer_options, block_index, prepared_weights=None, native_swiglu_out=None, native_result_output=None, native_result_element_offset=0, window_store=None):
    if not transformer_options.get(EXPERIMENTAL_FP16_KEY, False):
        return original_forward(x)
    from ..quantization.lora_precision import whole_linear
    if prepared_weights is None:
        up = whole_linear(module.fc1, x.half(), transformer_options)
    else:
        fc1_weight, fc1_bias, fc2_weight, fc2_bias = prepared_weights
        from comfy.ops import run_every_op
        run_every_op()
        up = module.fc1._forward(x.half(), fc1_weight, fc1_bias)
    if transformer_options.get(SCALED_FP16_SWIGLU_KEY, False):
        native_active = mlp_native.supports_scaled_swiglu(up, native_swiglu_out)
        if native_active:
            if native_swiglu_out is None:
                native_swiglu_out = torch.empty((up.shape[0], up.shape[1] // 2), dtype=torch.float16, device=up.device)
            swiglu = mlp_native.scaled_swiglu_out(up, native_swiglu_out, _SWIGLU_BRANCH_SCALE, _SWIGLU_FC2_SCALE)
        else:
            gate, value = up.chunk(2, dim=-1)
            scaled_value = value * (1.0 / _SWIGLU_BRANCH_SCALE)
            swiglu = torch.nn.functional.silu(gate).mul_(scaled_value)
            del gate, value, scaled_value
            swiglu.mul_(1.0 / _SWIGLU_FC2_SCALE)
        del up
        if prepared_weights is None or fc2_weight is None:
            projected = whole_linear(module.fc2, swiglu, transformer_options)
        else:
            run_every_op()
            projected = module.fc2._forward(swiglu, fc2_weight, fc2_bias)
        restore_scale = _SWIGLU_BRANCH_SCALE * _SWIGLU_FC2_SCALE
        if window_store is not None:
            if not native_active or restore_scale != 256.0:
                raise io_native.RetryWindow
            window, start = window_store
            window.store(projected, native_result_output, start)
            return native_result_output
        if native_active:
            if native_result_output is None:
                native_result_output = torch.empty(projected.shape, dtype=torch.float32, device=projected.device)
                native_result_element_offset = 0
            if mlp_native.supports_scale_store(projected, native_result_output, native_result_element_offset):
                mlp_native.scale_store_fp16_to_fp32(projected, native_result_output, native_result_element_offset, restore_scale)
                width = int(projected.shape[-1])
                row_start = int(native_result_element_offset) // width
                result = native_result_output[row_start:row_start + projected.shape[0]]
            else:
                result = projected.float().mul_(restore_scale)
        else:
            result = projected.float().mul_(restore_scale)
        return result
    gate, value = up.chunk(2, dim=-1)
    swiglu = torch.nn.functional.silu(gate.float()).mul_(value.float())
    fc2_input = (swiglu / 256.0).half()
    if prepared_weights is None or fc2_weight is None:
        projected = whole_linear(module.fc2, fc2_input, transformer_options)
    else:
        run_every_op()
        projected = module.fc2._forward(fc2_input, fc2_weight, fc2_bias)
    result = projected.float().mul_(256.0)
    return result

def _tensor_nbytes(value):
    if value is None:
        return 0
    return int(value.numel()) * int(value.element_size())

def _linear_weight_elements(linear):
    weight = getattr(linear, 'weight', None)
    shape = getattr(weight, 'shape', None)
    if shape is not None:
        try:
            return int(math.prod((int(value) for value in shape)))
        except (TypeError, ValueError):
            pass
    return int(getattr(linear, 'in_features')) * int(getattr(linear, 'out_features'))

def _mlp_weight_pair_driver_target_bytes(module, transformer_options):
    """Return the complete driver-visible budget for one prepared MLP pair."""
    mib = 1024 ** 2
    if weight_profile_from_options(transformer_options) != FP8_E4M3_PROFILE:
        return _MLP_WEIGHT_PAIR_DRIVER_FLOOR_MIB * mib
    elements = [_linear_weight_elements(module.fc1), _linear_weight_elements(module.fc2)]
    bias_elements = sum((int(getattr(linear, 'out_features', 0)) for linear in (module.fc1, module.fc2) if getattr(linear, 'bias', None) is not None))
    source_bytes = sum(elements)
    prepared_bytes = 2 * sum(elements) + 2 * bias_elements
    decode_scratch_bytes = max(elements)
    estimated_peak = source_bytes + prepared_bytes + decode_scratch_bytes
    target = math.ceil(estimated_peak * _FP8_MLP_WEIGHT_PAIR_SAFETY_RATIO)
    return math.ceil(target / mib) * mib

def _request_fp8_mlp_pair_headroom(module, device, transformer_options, *, snapshot=None, allow_vbar_release=True, partial_trim=False):
    """Recover the FP8 pair budget, then admit against measured driver headroom."""
    target = _mlp_weight_pair_driver_target_bytes(module, transformer_options)
    if snapshot is None:
        snapshot = _runtime_memory_snapshot(device)
    if weight_profile_from_options(transformer_options) != FP8_E4M3_PROFILE:
        return {'requested': False, 'performed': False, 'satisfied': int(snapshot['free_bytes']) >= target, 'before': snapshot, 'after': snapshot, 'target_free_bytes': target, 'reason': 'non-fp8-profile'}
    free_bytes = int(snapshot['free_bytes'])
    if free_bytes >= target:
        return {'requested': False, 'performed': False, 'satisfied': True, 'before': snapshot, 'after': snapshot, 'target_free_bytes': target, 'reason': 'enough-driver-free'}
    deficit = target - free_bytes
    reclaimable_bytes = int(snapshot.get('reclaimable_bytes', max(0, int(snapshot.get('reserved_bytes', 0)) - int(snapshot.get('allocated_bytes', 0)))))
    can_release = allow_vbar_release and callable(getattr(transformer_options.get(CONTROLLER_KEY), 'release_unpinned', None))
    if reclaimable_bytes < deficit and not can_release:
        return {'requested': False, 'performed': False, 'satisfied': False, 'before': snapshot, 'after': snapshot, 'target_free_bytes': target, 'reason': 'insufficient-reclaimable-deficit'}
    trim_mib = max(1, math.ceil(deficit / 1024**2))
    # A partial allocator return can avoid evicting the same number of
    # weight pages. Ignore small fragments unless they cover the deficit.
    if partial_trim and can_release and reclaimable_bytes >= 128 * 1024**2:
        trim_mib = min(128, trim_mib)
    try:
        result = request_cuda_headroom(
            device, transformer_options, reason='mlp-weight-pair', required_free_bytes=target,
            snapshot=snapshot, minimum_reclaimable_mib=trim_mib,
            allow_vbar_release=can_release)
    except (RuntimeError, MemoryError) as exc:
        oom = isinstance(exc, (torch.cuda.OutOfMemoryError, MemoryError)) or any(
            text in str(exc).lower() for text in ('out of memory', 'cuda_error_out_of_memory', 'cuda error: memory allocation'))
        if not can_release or not oom:
            raise
        after = _runtime_memory_snapshot(device)
        result = {'performed': False, 'satisfied': after['free_bytes'] >= target, 'before': snapshot, 'after': after, 'target_free_bytes': target, 'reason': 'pair-reclaim-allocation-error'}
    result['requested'] = True
    return result

def _retry_value_release(module, x, target, options):
    """Last chance before falling back to repeated per-chunk weight casts.

    Wait only for this owner's stream when normal cache/VBAR reclaim failed.
    The value allocation's nominal size is never added to the admission budget.
    """
    from ..quantization.fp8_pages import ACTIVE
    from ..quantization.fp8_output_projection import UPCOMING_PAIR
    pair = UPCOMING_PAIR.get()
    session = ACTIVE.get()
    if (session is None or pair is None or len(pair) != 4
            or pair[2] is not module or pair[1] != x.device
            or pair[3].pop('temporary_value_rows', None) != len(x)
            or torch.cuda.current_device() != x.device.index
            or torch.cuda.is_current_stream_capturing()):
        return None
    session.stats['temporary_value_rechecks'] += 1
    torch.cuda.current_stream(x.device).synchronize()
    snap = _runtime_memory_snapshot(x.device)
    if snap['free_bytes'] < target:
        result = request_cuda_headroom(
            x.device, options, reason='mlp-after-temporary-value',
            snapshot=snap, required_free_bytes=target, minimum_reclaimable_mib=0,
            allow_vbar_release=False)
        snap = result['after']
    if snap['free_bytes'] >= target:
        session.stats['temporary_value_pair_restored'] += 1
    return snap['free_bytes']


def _allocate_mlp_output(shape, dtype, device, options):
    return allocate_with_recovery(lambda: torch.empty(shape, dtype=dtype, device=device), device, options, required_bytes=math.prod(shape) * dtype.itemsize, reason='mlp-output-allocation')

def _pressure_key(device, tokens):
    return f'{device}:{int(tokens)}'

def _pressure_limit(options, device, tokens, proposed):
    state = options.get(RUNTIME_KEY, {})
    return min(proposed, state.get('mlp_pressure_caps', {}).get(_pressure_key(device, tokens), proposed))

def _record_chunk_pressure(options, device, tokens, rows, *, fallback_rows=None):
    if rows < 640:
        return
    state = _runtime_state(options)
    caps = state.setdefault('mlp_pressure_caps', {})
    key = _pressure_key(device, tokens)
    cap = max(640, rows // 2 // 256 * 256)
    if fallback_rows is not None:
        cap = min(cap, fallback_rows)
    caps[key] = min(caps.get(key, rows), cap)

def _call_mlp_chunk(module, original_forward, x, options, block_index, sequence_tokens=None, **kwargs):

    def compute():
        with owned_casts((module.fc1, module.fc2), x.device, options):
            return _call_mlp(module, original_forward, x, options, block_index, **kwargs)
    if not x.is_cuda or kwargs.get('prepared_weights') is not None:
        return _call_mlp(module, original_forward, x, options, block_index, **kwargs)
    fc1_width = int(getattr(module.fc1, 'out_features', x.shape[-1] * 2))
    fc2_width = int(getattr(module.fc2, 'out_features', x.shape[-1]))
    weight_elements = max(int(getattr(module.fc1, 'in_features', x.shape[-1])) * fc1_width, int(getattr(module.fc2, 'in_features', fc1_width // 2)) * fc2_width)
    required = max(_MLP_WEIGHT_PAIR_DRIVER_FLOOR_MIB * 1024 ** 2, 12 * weight_elements + int(x.shape[0]) * (fc1_width * 4 + fc2_width * 8))
    return allocate_with_recovery(compute, x.device, options, required_bytes=required, reason='mlp-chunk-execution', on_oom=(lambda: _record_chunk_pressure(options, x.device, sequence_tokens, int(x.shape[0]))) if sequence_tokens is not None and options.get(ADAPTIVE_KEY, False) else None)

def _is_weight_pair_resource_error(exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    message = str(exc).lower()
    return any((marker in message for marker in ('out of memory', 'vbar_fault', 'vbar fault', 'result 2', 'cuda error: memory allocation', 'cudamalloc')))

@contextmanager
def _prepare_mlp_weight_pair(module, x, transformer_options):
    """Prepare and pin fc1/fc2 once for all chunks in this MLP invocation."""
    from ..quantization.lora_precision import prepare
    if not all((hasattr(linear, '_forward') for linear in (module.fc1, module.fc2))):
        raise _WeightPairUnsupported('H3 MLP weight-pair reuse requires ComfyUI Linear._forward.')
    if any((getattr(linear, 'pre_quant_scale', None) is not None for linear in (module.fc1, module.fc2))):
        raise _WeightPairUnsupported('H3 MLP weight-pair reuse does not accept pre_quant_scale.')
    with owned_casts((module.fc1, module.fc2), x.device, transformer_options), ExitStack() as stack:
        fc1_weight, fc1_bias = prepare(stack,module.fc1,x.device,torch.float16,transformer_options)
        fc2_weight, fc2_bias = prepare(stack,module.fc2,x.device,torch.float16,transformer_options)
        weights = (fc1_weight, fc1_bias, fc2_weight, fc2_bias)
        yield (weights, sum((_tensor_nbytes(value) for value in weights)))

# Keep the same final GEMM as the low-memory path. For these H3 dimensions
# the SM70 cuBLAS 12.8.4 sweeps agree at 1, 2 and 4..11 groups of 640.
# 3, 12 and 13 groups change at least one of the two reductions.
_REPLAY_UNIT = 640

def _replay_rows(rows):
    if rows < _REPLAY_UNIT:
        return rows
    groups = min(11, rows // _REPLAY_UNIT)
    return (2 if groups == 3 else groups) * _REPLAY_UNIT

def _replay_pair(x, pair, options):
    # Empirical launch profile. Do not change process-wide math flags or
    # pin future calls to today's free memory. An unpaired retry must not
    # pay for extra weight preparations.
    up, up_bias, down, down_bias = pair
    return (sys.platform == 'win32' and torch.__version__ == '2.8.0+cu128'
            and weight_profile_from_options(options) in (FP8_E4M3_PROFILE, *grouped_mlp.GROUPED)
            and down is not None
            and not torch.is_grad_enabled() and x.dtype == torch.float32
            and x.shape[1] == 5376 and up_bias is None and down_bias is None
            and up.shape == (28672, 5376) and down.shape == (5376, 14336)
            and up.dtype == down.dtype == torch.float16
            and up.device == down.device == x.device
            and up.is_contiguous() and down.is_contiguous()
            and torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            and not torch.backends.cuda.matmul.allow_fp16_accumulation
            and torch.cuda.get_device_capability(x.device) == (7, 0))

def _balanced_chunk_tokens(tokens, target, alignment=256, minimum=640):
    """Choose the largest balanced chunk that stays inside a live limit."""
    tokens = max(1, int(tokens))
    target = max(1, int(target))
    alignment = max(1, int(alignment))
    minimum = max(1, int(minimum))
    if tokens <= target:
        return tokens
    if target <= minimum or target < alignment:
        return minimum
    # First feasible count after rounding the limit down to a whole
    # alignment. Same partition as searching successive chunk counts.
    limit = target // alignment * alignment
    chunks = (tokens + limit - 1) // limit
    span = chunks * alignment
    return max(minimum, ((tokens + span - 1) // span) * alignment)

def _select_chunk_tokens(tokens, x, module, experimental_fp16=False, native_headroom_policy=False, runtime_memory=None, compact_full=False, *, windows=None, options=None):
    """Budget an H3 MLP call before the quantized fc1 allocation occurs."""
    device = x.device
    if device.type != 'cuda':
        return (tokens, 'non_cuda_full', {})
    mib = 1024 ** 2
    if runtime_memory is None:
        runtime_memory = _runtime_memory_snapshot(device)
    free_bytes = runtime_memory['free_bytes']
    total_bytes = runtime_memory['total_bytes']
    allocated_bytes = runtime_memory['allocated_bytes']
    reserved_bytes = runtime_memory['reserved_bytes']
    reusable_cache_bytes = max(0, reserved_bytes - allocated_bytes)
    credited_cache_bytes = 0 if native_headroom_policy else reusable_cache_bytes
    cache_credit_allowed = credited_cache_bytes > 0
    effective_bytes = free_bytes + credited_cache_bytes
    fc1_width = int(getattr(module.fc1, 'out_features', x.shape[-1] * 2))
    fc2_width = int(getattr(module.fc2, 'out_features', x.shape[-1]))
    chunk_scratch_bytes_per_token = fc1_width * 4 + fc1_width // 2 * 4
    persistent_output_bytes = int(tokens) * fc2_width * 4
    bytes_per_token = chunk_scratch_bytes_per_token + fc2_width * 4
    safety_bytes = max(int(total_bytes * 0.1), 1536 * mib)
    transfer_reserve_bytes = max(512 * mib, int(total_bytes * 0.04))
    allocator_effective_bytes = free_bytes + reusable_cache_bytes
    profile = weight_profile_from_options(options) if windows is not None and options is not None else None
    windowed = (windows is not None and profile in WINDOWED_VIDEO_PROFILES
                and native_headroom_policy and experimental_fp16 and not compact_full
                and options.get(SCALED_FP16_SWIGLU_KEY, False)
                and x.dtype == torch.float32 and x.ndim == 2 and x.size(1) == fc2_width
                and tokens >= grouped_mlp.MIN_WINDOW_ROWS and fc1_width > 0)
    pair_reserve = 0
    if windowed:
        from ..quantization.fp8_residual import WindowBudget
        pair_reserve = (_mlp_weight_pair_driver_target_bytes(module, options)
                        if profile == FP8_E4M3_PROFILE else grouped_mlp.target(module, profile))
        # The safety allowance already covers weight preparation. Never
        # count the same workspace twice or spend idle allocator pages.
        reserve_bytes = max(safety_bytes, pair_reserve) + transfer_reserve_bytes
        activation_usable_bytes = max(0, free_bytes - reserve_bytes)
        windows.budget = WindowBudget(
            activation_usable_bytes, fc2_width, fc1_width,
            keep_swiglu=profile == FP8_E4M3_PROFILE,
            indexed=any(torch.is_tensor(r) and r.ndim for _, _, r in windows.segments))
        windows.progressive = True
        budget_tokens = windows.budget.tile_limit()
        # FC2 writes into the disposable normalized window, not a full
        # output. The window itself is included in the phase maximum.
        persistent_output_bytes = 0
        chunk_scratch_bytes_per_token = windows.budget.project + windows.budget.scratch
    else:
        reserve_bytes = safety_bytes + transfer_reserve_bytes
        activation_usable_bytes = reusable_cache_bytes + max(0, free_bytes - reserve_bytes)
        chunk_usable_bytes = max(0, activation_usable_bytes - persistent_output_bytes)
        budget_tokens = max(1, int(chunk_usable_bytes // max(1, chunk_scratch_bytes_per_token)))
    reference_bytes = 16 * 1024 ** 3
    hard_full_limit = int(32768 * total_bytes / reference_bytes)
    hard_full_limit = max(8192, min(65536, hard_full_limit))
    hard_full_limit = hard_full_limit // 1024 * 1024
    maximum = min(tokens, hard_full_limit)
    if windowed:
        maximum = min(maximum, _NATIVE_CHUNK_CAP)
    target = min(maximum, budget_tokens)
    minimum = 640 if experimental_fp16 else 512
    if target >= tokens and tokens <= hard_full_limit:
        selected = tokens
        reason = 'runtime_budget_full'
    elif experimental_fp16:
        selected = _balanced_chunk_tokens(tokens, target, alignment=256, minimum=minimum)
        reason = 'balanced_measured_full_limit' if tokens > hard_full_limit else 'balanced_runtime_memory_budget'
    else:
        candidates = (16384, 8192, 4096, 2048, 1024, 512)
        selected = next((value for value in candidates if value <= target), minimum)
        reason = 'measured_full_limit' if tokens > hard_full_limit else 'runtime_memory_budget'
    details = {'driver_free_mib': free_bytes / mib, 'reusable_cache_mib': reusable_cache_bytes / mib, 'credited_cache_mib': credited_cache_bytes / mib, 'cache_credit_allowed': cache_credit_allowed, 'effective_mib': effective_bytes / mib, 'allocator_effective_mib': allocator_effective_bytes / mib, 'activation_usable_mib': activation_usable_bytes / mib, 'safety_mib': safety_bytes / mib, 'transfer_reserve_mib': transfer_reserve_bytes / mib, 'estimated_full_mib': tokens * bytes_per_token / mib, 'persistent_output_mib': persistent_output_bytes / mib, 'chunk_scratch_mib_per_token': chunk_scratch_bytes_per_token / mib, 'budget_tokens': budget_tokens, 'hard_full_limit': hard_full_limit, 'selection_cap': hard_full_limit}
    if windowed:
        rows = min(tokens, windows.planned_rows(selected))
        details.update(pair_reserve_mib=pair_reserve / mib, selection_cap=maximum,
                       planned_window_rows=rows, planned_peak_mib=windows.budget.peak(rows, selected) / mib,
                       minimum_requires_recovery=budget_tokens < minimum)
        reason = 'window_minimum_probe' if budget_tokens < minimum else 'window_budget'
    if compact_full and selected < tokens:
        details['fallback_chunk_tokens'] = selected
        return (tokens, 'compact_activation_full', details)
    return (selected, reason, details)

def _runtime_memory_snapshot(device):
    return memory_snapshot(device)

def _compact_full_fits(x, module, memory, baseline_rows=0):
    """Bound the peak live activation bytes of one scaled FP16 MLP call."""
    rows, hidden = x.shape
    up = getattr(module.fc1, 'out_features', 0)
    out = getattr(module.fc2, 'out_features', 0)
    if min(up, out) <= 0:
        return False
    # FC1 input + output, eager SwiGLU (including its two half-width
    # temporaries), and FC2/FP32 store. The caller already owns x.
    per_row = max(2 * (hidden + up), 4 * up, up + 6 * out)
    peak = rows * per_row
    extra = max(0, rows - baseline_rows) * per_row
    mib = 1024 ** 2
    # Limit trials to small activations even when a long graph has ample
    # cache. A fixed tile already requires its own working set. Budget the
    # extra rows above that baseline, retaining driver room and an OOM retry.
    reserve = min(128 * mib, extra) if baseline_rows else 128 * mib
    if peak > min(memory['total_bytes'] // 32, 512 * mib):
        return False
    if memory['free_bytes'] >= extra + reserve:
        return True
    # A short W4 tail can be smaller than the allocator's granularity.
    # Try one bounded whole GEMM inside the current graph. The caller
    # already has a pressure cap and a transaction-safe 4096-row fallback.
    if (baseline_rows > 0 and 0 < extra <= 16 * mib
            and getattr(x, 'is_cuda', False) and getattr(x, 'device', None) is not None
            and getattr(module.fc1, 'quant_format', None) == 'asym_w4a8_int8'):
        from ..memory.graph_capacity import active_primary_graph
        return active_primary_graph(x.device) is not None
    return False

def _mlp_step_key(transformer_options, block_index):
    """Return one stable key for every block in a denoising step."""
    sigmas = transformer_options.get('sigmas')
    try:
        sigma = float(torch.as_tensor(sigmas).reshape(-1)[0].item())
        return ('sigma', f'{sigma:.12g}')
    except (TypeError, ValueError, IndexError, RuntimeError):
        epoch = int(transformer_options.get(MLP_STEP_EPOCH_KEY, 0))
        if int(block_index) == 0:
            epoch += 1
            transformer_options[MLP_STEP_EPOCH_KEY] = epoch
        return ('epoch', epoch)

def _trim_if_needed(device, transformer_options, runtime_memory=None):
    if device.type != 'cuda' or not transformer_options.get(CACHE_TRIM_KEY, False):
        return False
    configured_threshold = max(0.0, float(transformer_options.get(CACHE_TRIM_THRESHOLD_KEY, 4096)))
    if runtime_memory is None:
        runtime_memory = _runtime_memory_snapshot(device)
    result = request_cuda_headroom(device, transformer_options, reason='mlp-soft-floor', required_free_bytes=None, snapshot=runtime_memory, honor_cooldown=True, soft_free_floor_mib=configured_threshold)
    return result['after'] if result['performed'] else None

def _make_forward(original_forward, block_index, transformer_options, expected_dynamic_vbar_controller=None):
    """Chunk the leading token dimension without retaining chunk outputs."""

    def chunked_forward(self, x, *, residual_windows=None):
        runtime_memory = _runtime_memory_snapshot(x.device) if x.device.type == 'cuda' else None
        # The allocator already measured the post-trim state. No CUDA
        # operation intervenes before the budget reads this snapshot.
        runtime_memory = _trim_if_needed(x.device, transformer_options, runtime_memory=runtime_memory) or runtime_memory
        controller = transformer_options.get(CONTROLLER_KEY)
        if expected_dynamic_vbar_controller is not None:
            if controller is not expected_dynamic_vbar_controller:
                raise RuntimeError(f'H3 native Dynamic VBAR policy binding was lost before MLP block {block_index}.')
        adaptive = bool(transformer_options.get(ADAPTIVE_KEY, False))
        full_tokens = int(x.shape[0]) if x.ndim else 0
        fixed_rows = max(0, int(transformer_options.get(OPTION_KEY, 0)))
        compact_full = (residual_windows is None and (adaptive or transformer_options.get(BOUNDED_FULL_KEY, False))
                        and x.is_cuda and x.ndim == 2 and 640 < full_tokens <= _NATIVE_CHUNK_CAP
                        and not torch.is_grad_enabled() and not INSIDE_TILED_BLOCK.get()
                        and transformer_options.get(SCALED_FP16_SWIGLU_KEY, False)
                        and _compact_full_fits(x, self, runtime_memory, 0 if adaptive else fixed_rows))
        details = {}
        if adaptive:
            selections = transformer_options.setdefault('v100_mlp_auto_selections', {})
            experimental_fp16 = bool(transformer_options.get(EXPERIMENTAL_FP16_KEY, False))
            scaled_fp16_swiglu = bool(transformer_options.get(SCALED_FP16_SWIGLU_KEY, False))
            selection_key = (x.device.type, x.device.index, int(x.shape[0]), experimental_fp16, scaled_fp16_swiglu)
            selected, reason, details = _select_chunk_tokens(
                full_tokens, x, self, experimental_fp16, native_headroom_policy=controller is not None,
                runtime_memory=runtime_memory, compact_full=compact_full,
                windows=residual_windows, options=transformer_options)
            if 'planned_window_rows' in details:
                selection_key += ('residual_window', weight_profile_from_options(transformer_options))
            selected = _pressure_limit(transformer_options, x.device, int(x.shape[0]), selected)
            if controller is not None and selected > _NATIVE_CHUNK_CAP:
                selected = _balanced_chunk_tokens(int(x.shape[0]), _NATIVE_CHUNK_CAP, alignment=256, minimum=640)
                reason = 'native_dynamic_vbar_correctness_cap'
            previous_selected = selections.get(selection_key)
            step_key = _mlp_step_key(transformer_options, block_index)
            step_freezes = transformer_options.setdefault(MLP_STEP_FREEZE_KEY, {})
            frozen = step_freezes.get(selection_key)
            same_step = bool(isinstance(frozen, dict) and frozen.get('step_key') == step_key)
            upgrade_states = transformer_options.setdefault('v100_mlp_upgrade_states', {})
            upgrade_state = upgrade_states.setdefault(selection_key, {'candidate': None, 'stable_calls': 0})
            if same_step and selected >= int(frozen['chunk_tokens']):
                selections[selection_key] = int(frozen['chunk_tokens'])
                reason = 'denoise_step_frozen_no_upgrade'
            elif previous_selected is None or selected < previous_selected:
                selections[selection_key] = selected
                upgrade_state['candidate'] = None
                upgrade_state['stable_calls'] = 0
            elif selected == previous_selected:
                upgrade_state['candidate'] = None
                upgrade_state['stable_calls'] = 0
            else:
                budget_has_margin = compact_full or bool(details and details['budget_tokens'] >= selected + _UPGRADE_BUDGET_MARGIN_TOKENS)
                if budget_has_margin:
                    if upgrade_state['candidate'] == selected:
                        upgrade_state['stable_calls'] += 1
                    else:
                        upgrade_state['candidate'] = selected
                        upgrade_state['stable_calls'] = 1
                    if upgrade_state['stable_calls'] >= _UPGRADE_STABLE_CALLS:
                        selections[selection_key] = selected
                        reason = 'stable_runtime_budget_upgrade'
                        upgrade_state['candidate'] = None
                        upgrade_state['stable_calls'] = 0
                else:
                    upgrade_state['candidate'] = None
                    upgrade_state['stable_calls'] = 0
            applied = selections[selection_key]
            step_freezes[selection_key] = {'step_key': step_key, 'chunk_tokens': int(applied)}
            chunk_tokens = selections[selection_key]
        else:
            chunk_tokens = fixed_rows
            if transformer_options.get(BOUNDED_FULL_KEY, False):
                details['fallback_chunk_tokens'] = chunk_tokens
                chunk_tokens = _pressure_limit(transformer_options, x.device, full_tokens,
                                               full_tokens if compact_full else chunk_tokens)
        if compact_full and chunk_tokens >= full_tokens:
            try:
                with owned_casts((self.fc1, self.fc2), x.device, transformer_options):
                    return _call_mlp(self, original_forward, x, transformer_options, block_index)
            except torch.cuda.OutOfMemoryError:
                pass
            # Release the failed call frame before allocating smaller tiles.
            fallback = details.get('fallback_chunk_tokens', chunk_tokens)
            _record_chunk_pressure(transformer_options, x.device, full_tokens, full_tokens, fallback_rows=fallback)
            chunk_tokens = _pressure_limit(transformer_options, x.device, full_tokens, fallback)
            if adaptive:
                selections[selection_key] = chunk_tokens
                step_freezes[selection_key]['chunk_tokens'] = chunk_tokens
        if chunk_tokens == 0 or x.ndim != 2 or x.shape[0] <= chunk_tokens:
            if residual_windows is not None:
                return residual_windows.apply(x, full_tokens, lambda h: _call_mlp(
                    self, original_forward, h, transformer_options, block_index))
            return _call_mlp(self, original_forward, x, transformer_options, block_index)
        tokens = int(x.shape[0])
        chunks = math.ceil(tokens / chunk_tokens)

        def run_chunks(prepared_weights, chunk_tokens):
            window_native = (residual_windows is not None
                             and weight_profile_from_options(transformer_options) in grouped_mlp.GROUPED
                             and grouped_mlp.supports(self, weight_profile_from_options(transformer_options)))
            native_chunk_path = bool((prepared_weights is not None or window_native) and transformer_options.get(SCALED_FP16_SWIGLU_KEY, False) and x.is_cuda and (x.dtype in (torch.float16, torch.float32)) and mlp_native.available_for(x.device))
            replay = (native_chunk_path and prepared_weights is not None and adaptive
                      and _REPLAY_UNIT < chunk_tokens <= _NATIVE_CHUNK_CAP
                      and _replay_pair(x, prepared_weights, transformer_options))
            output = None
            swiglu_scratch = None
            if native_chunk_path:
                fc1_width = int(getattr(self.fc1, 'out_features', x.shape[-1] * 2))
                fc2_width = int(getattr(self.fc2, 'out_features', x.shape[-1]))
                if residual_windows is None:
                    output = _allocate_mlp_output((tokens, fc2_width), torch.float32, x.device, transformer_options)
                scratch_rows = _replay_rows(chunk_tokens) if replay else chunk_tokens
                if weight_profile_from_options(transformer_options) not in grouped_mlp.GROUPED:
                    swiglu_scratch = torch.empty((min(tokens, scratch_rows), fc1_width // 2), dtype=torch.float16, device=x.device)
            if residual_windows is not None:
                def project(h, fused=None):
                    start = 0
                    while start < len(h):
                        limit = _pressure_limit(transformer_options, x.device, tokens, chunk_tokens)
                        rows = min(limit, len(h) - start)
                        if replay:
                            rows = _replay_rows(rows)
                        dest = h[start:start+rows]
                        source = fused.input(dest, start) if fused is not None else dest
                        # FC1 consumes the normalized rows before the FP32
                        # result store reuses that same, disposable storage.
                        part = _call_mlp_chunk(
                            self, original_forward, source, transformer_options, block_index,
                            sequence_tokens=tokens, prepared_weights=prepared_weights,
                            native_swiglu_out=swiglu_scratch[:rows] if swiglu_scratch is not None else None,
                            native_result_output=dest if native_chunk_path else None,
                            **({'window_store': (fused, start)} if fused is not None else {}))
                        if part.data_ptr() != dest.data_ptr():
                            if fused is not None:
                                raise io_native.RetryWindow
                            dest.copy_(part)
                        del part, source, dest
                        start += rows
                    return h
                if native_chunk_path and transformer_options.get(EXPERIMENTAL_FP16_KEY, False):
                    if replay:
                        return residual_windows.apply(x, chunk_tokens, project, try_fusion=True,
                                                      row_alignment=_REPLAY_UNIT, tile_rows=scratch_rows)
                    return residual_windows.apply(x, chunk_tokens, project, try_fusion=True)
                return residual_windows.apply(x, chunk_tokens, project)
            chunk_start = 0
            while chunk_start < tokens:
                current_limit = _pressure_limit(transformer_options, x.device, tokens, chunk_tokens)
                rows = min(current_limit, tokens - chunk_start)
                if replay:
                    rows = _replay_rows(rows)
                part = _call_mlp_chunk(self, original_forward, x[chunk_start:chunk_start + rows], transformer_options, block_index, sequence_tokens=tokens, prepared_weights=prepared_weights, native_swiglu_out=swiglu_scratch[:rows] if swiglu_scratch is not None else None, native_result_output=output, native_result_element_offset=chunk_start * output.shape[1] if output is not None else 0)
                if output is None:
                    output = _allocate_mlp_output((tokens,) + tuple(part.shape[1:]), part.dtype, part.device, transformer_options)
                target = output[chunk_start:chunk_start + part.shape[0]]
                if not (target.dtype == part.dtype and target.shape == part.shape and (target.data_ptr() == part.data_ptr())):
                    target.copy_(part)
                del part
                chunk_start += rows
            return output

        def execute_chunks(prepared_weights=None):
            # The caller owns the weight pair across every attempt. Only
            # discard the tile scratch and the current uncommitted window.
            nonlocal chunk_tokens
            if 'planned_window_rows' in details:
                # A small pre-cast budget can mean the weight pair is
                # already resident. Only after successful acquisition may
                # a live driver reading replace this conservative estimate.
                # Keep the GEMM selection and the Norm2 reserve unchanged.
                budget = residual_windows.budget
                budget.available = budget.initial_available
                if (prepared_weights is not None and prepared_weights[2] is not None
                        and details['minimum_requires_recovery']):
                    free, total = torch.cuda.mem_get_info(x.device)
                    budget.available = max(0, free - max(512 << 20, int(total * .04)))
                if prepared_weights is None and residual_windows.active_rows is not None:
                    # Losing replay alignment on a plain-cast fallback cannot
                    # justify a larger window than the last attempted one.
                    old = residual_windows.active_rows
                    residual_windows.window_cap = min(old, residual_windows.window_cap or old)
                if residual_windows.window_cap is not None and chunk_tokens > residual_windows.window_cap:
                    chunk_tokens = residual_windows.window_cap
                    selections[selection_key] = chunk_tokens
                    step_freezes[selection_key]['chunk_tokens'] = chunk_tokens
                    upgrade_state.update(candidate=None, stable_calls=0)
            while True:
                try:
                    return run_chunks(prepared_weights, chunk_tokens)
                except torch.cuda.OutOfMemoryError as exc:
                    if ('planned_window_rows' not in details or residual_windows.committing
                            or chunk_tokens <= _REPLAY_UNIT or residual_windows.cursor >= tokens):
                        raise
                    import traceback
                    traceback.clear_frames(exc.__traceback__)
                    free, total = torch.cuda.mem_get_info(x.device)
                    if free <= max(512 << 20, int(total * .04)):
                        raise
                    # A retry must never enlarge the outer window, including
                    # when we fall back from a replayable pair to plain casts.
                    prior = residual_windows.active_rows or residual_windows.planned_rows(chunk_tokens)
                    cap = residual_windows.window_cap
                    residual_windows.window_cap = min(prior, cap) if cap is not None else prior
                    smaller = max(_REPLAY_UNIT, (chunk_tokens // 2 // _REPLAY_UNIT) * _REPLAY_UNIT)
                    chunk_tokens = min(smaller, residual_windows.window_cap)
                    selections[selection_key] = chunk_tokens
                    step_freezes[selection_key]['chunk_tokens'] = chunk_tokens
                    upgrade_state.update(candidate=None, stable_calls=0)
                    from ..quantization.fp8_pages import ACTIVE
                    session = ACTIVE.get()
                    if session is not None:
                        session.stats['mlp_tile_reductions'] += 1

        if torch.is_grad_enabled() and x.requires_grad:
            result = torch.cat([_call_mlp(self, original_forward, part, transformer_options, block_index) for part in x.split(chunk_tokens, dim=0)], dim=0)
        else:
            pair_eligible = bool(chunks > 1 and x.is_cuda and transformer_options.get(EXPERIMENTAL_FP16_KEY, False) and (transformer_options.get(CONTROLLER_KEY) is not None))
            if pair_eligible and weight_profile_from_options(transformer_options) in grouped_mlp.GROUPED:
                if runtime_memory is None:
                    runtime_memory = _runtime_memory_snapshot(x.device)
                choice = grouped_mlp.choose(self, x, transformer_options, runtime_memory,
                                            chunk_tokens, residual_windows)
                if choice != 'ordinary':
                    prepare_pair = grouped_mlp.prepare_up if choice == 'up' else _prepare_mlp_weight_pair
                    try:
                        with prepare_pair(self, x, transformer_options) as (prepared_weights, _):
                            result = execute_chunks(prepared_weights)
                            if choice == 'pair' and residual_windows is not None:
                                residual_windows.used_pair=(id(self),x.device,len(x),chunk_tokens)
                    except (_WeightPairUnsupported, torch.cuda.OutOfMemoryError):
                        if getattr(residual_windows, 'committing', False):
                            raise
                        choice = 'ordinary'
                    except Exception as exc:
                        if getattr(residual_windows, 'committing', False) or not _is_weight_pair_resource_error(exc):
                            raise
                        choice = 'ordinary'
                    finally:
                        prepared_weights = None
                if choice == 'ordinary':
                    # ResidualWindows commits only successful windows. On
                    # allocation failure it resumes at the first untouched row.
                    result = execute_chunks()
            elif pair_eligible:
                driver_free_before_mib = details.get('driver_free_mib')
                if driver_free_before_mib is None:
                    if runtime_memory is None:
                        runtime_memory = _runtime_memory_snapshot(x.device)
                    driver_free_before_mib = runtime_memory['free_bytes'] / 1024 ** 2
                pair_target_bytes = _mlp_weight_pair_driver_target_bytes(self, transformer_options)
                pair_target_mib = pair_target_bytes / 1024 ** 2
                if weight_profile_from_options(transformer_options) == FP8_E4M3_PROFILE and driver_free_before_mib < pair_target_mib:
                    headroom_snapshot = runtime_memory
                    if headroom_snapshot is None:
                        headroom_snapshot = _runtime_memory_snapshot(x.device)
                    headroom = _request_fp8_mlp_pair_headroom(
                        self, x.device, transformer_options, snapshot=headroom_snapshot,
                        partial_trim=getattr(residual_windows, 'progressive', False))
                    after = headroom.get('after') or headroom_snapshot
                    driver_free_before_mib = int(after['free_bytes']) / 1024 ** 2
                    if driver_free_before_mib < pair_target_mib and residual_windows is not None:
                        measured = _retry_value_release(self, x, pair_target_bytes, transformer_options)
                        if measured is not None:
                            driver_free_before_mib = int(measured) / 1024 ** 2
                if driver_free_before_mib < pair_target_mib:
                    from ..memory.runtime_memory import _runtime_state
                    result = execute_chunks()
                else:
                    fallback_exc = None
                    try:
                        with _prepare_mlp_weight_pair(self, x, transformer_options) as (prepared_weights, _):
                            result = execute_chunks(prepared_weights)
                    except _WeightPairUnsupported as exc:
                        fallback_exc = type(exc).__name__
                    except Exception as exc:
                        if getattr(residual_windows, 'committing', False) or not _is_weight_pair_resource_error(exc):
                            raise
                        fallback_exc = type(exc).__name__
                    if fallback_exc is not None:
                        prepared_weights = None
                        fallback_key = (x.device.index, block_index, fallback_exc)
                        if fallback_key not in _weight_pair_fallback_reported:
                            _weight_pair_fallback_reported.add(fallback_key)
                            LOGGER.warning('H3 Dynamic MLP weight-pair reuse fallback: block=%d chunks=%d reason=%s. Restoring the validated per-chunk cast path.', block_index, chunks, fallback_exc)
                        torch.cuda.synchronize(x.device)
                        torch.cuda.empty_cache()
                        result = execute_chunks()
            else:
                result = execute_chunks()
        _trim_if_needed(x.device, transformer_options)
        return result
    setattr(chunked_forward, PATCH_MARKER, True)
    setattr(chunked_forward, ORIGINAL_FORWARD_ATTR, _unwrap_our_forward(original_forward))
    setattr(chunked_forward, CONTROLLER_ATTR, expected_dynamic_vbar_controller)
    return chunked_forward

class H3TokenwiseMLPChunking:
    """Adapter for H3's validated [tokens, hidden] token-independent MLPs."""

    def patch(self, model, chunk_tokens=512, cache_trim=True, cache_trim_threshold_mb=2048, adaptive=False, experimental_fp16=False, scaled_fp16_swiglu=False, dynamic_vbar_controller=None):
        chunk_tokens = max(0, int(chunk_tokens))
        if chunk_tokens == 0:
            return (model,)
        patched = model.clone()
        diffusion_model = patched.get_model_object('diffusion_model')
        blocks = getattr(diffusion_model, 'blocks', None)
        if not blocks:
            raise RuntimeError('H3 MLP chunking expected diffusion_model.blocks.')
        transformer_options = patched.model_options.setdefault('transformer_options', {})
        transformer_options[OPTION_KEY] = chunk_tokens
        transformer_options[ADAPTIVE_KEY] = bool(adaptive)
        transformer_options[CACHE_TRIM_KEY] = bool(cache_trim)
        transformer_options[CACHE_TRIM_THRESHOLD_KEY] = max(0, int(cache_trim_threshold_mb))
        transformer_options[QKV_CHUNKING_KEY] = bool(adaptive)
        transformer_options[QKV_CHUNK_TOKENS_KEY] = 1024
        transformer_options[QKV_CHUNK_THRESHOLD_KEY] = 38000
        transformer_options[QKV_CACHE_TRIM_THRESHOLD_KEY] = max(0, int(cache_trim_threshold_mb))
        transformer_options[EXPERIMENTAL_FP16_KEY] = bool(experimental_fp16)
        transformer_options[SCALED_FP16_SWIGLU_KEY] = bool(experimental_fp16 and scaled_fp16_swiglu)
        if dynamic_vbar_controller is not None:
            transformer_options[CONTROLLER_KEY] = dynamic_vbar_controller
        count = 0
        for index, block in enumerate(blocks):
            mlp = getattr(block, 'mlp', None)
            if mlp is None or not all((hasattr(mlp, name) for name in ('fc1', 'fc2'))):
                raise RuntimeError(f'H3 MLP chunking rejected block {index}: incompatible MLP.')
            key = f'diffusion_model.blocks.{index}.mlp.forward'
            existing = patched.object_patches.get(key)
            if existing is not None:
                function = getattr(existing, '__func__', existing)
                if not getattr(function, PATCH_MARKER, False):
                    raise RuntimeError(f'H3 MLP chunking found another patch at {key}.')
                base_forward = _unwrap_our_forward(existing)
            else:
                base_forward = _unwrap_our_forward(mlp.forward)
            patched.add_object_patch(key, types.MethodType(_make_forward(base_forward, index, transformer_options, dynamic_vbar_controller), mlp))
            count += 1
        if dynamic_vbar_controller is not None:
            for index in range(count):
                key = f'diffusion_model.blocks.{index}.mlp.forward'
                function = getattr(patched.object_patches[key], '__func__', None)
                if getattr(function, CONTROLLER_ATTR, None) is not dynamic_vbar_controller:
                    raise RuntimeError(f'H3 native Dynamic VBAR integration check failed at MLP block {index}.')
        return (patched,)
