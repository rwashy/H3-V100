"""Row-wise scheduling of the original RMSNorm, with bounded scratch space."""
import logging
from contextvars import ContextVar
import torch
LOGGER = logging.getLogger(__name__)
MARKER = '_h3_v100_bounded_norm'
CHUNK_ROWS = 1024
CURRENT_OPTIONS = ContextVar('h3_norm_options', default=None)

def plan_rows(tokens, width, free_bytes, reserve_bytes):
    """Use full RMSNorm when affordable; otherwise bound its two tile outputs.

    Inactive allocator totals are deliberately excluded. A real allocation
    can still fail; the execution loop owns bounded recovery for that case.
    """
    row_bytes = int(width) * 4
    slack = 2 * 1024 ** 2 + int(tokens) * 8
    available = max(0, int(free_bytes) - int(reserve_bytes) - slack)
    output = int(tokens) * row_bytes
    if available >= 2 * output:
        return int(tokens)
    affordable = max(0, (available - output) // (2 * row_bytes))
    if affordable >= 256:
        affordable = affordable // 256 * 256
    return min(int(tokens), int(affordable))

def execute_with_recovery(original_forward, x, rows, recover):
    """Release failed frame/output before retrying, and never mutate residual."""
    while True:
        failure = None
        try:
            return original_forward(x) if rows >= x.shape[0] else run_chunked_norm(original_forward, x, rows)
        except torch.cuda.OutOfMemoryError as error:
            failure = type(error).__name__
        if rows <= 1:
            raise torch.cuda.OutOfMemoryError('H3 norm2 minimum workspace failed; full output still required: ' + failure) from None
        rows = max(1, rows // 2)
        recover(rows, failure)

_STABLE_ROWS = 16


def _stable_spans(tokens, cap):
    """Keep the same call count and cap. Reserve 16 rows per remaining call.

    Only when the last calls cannot all have 16 distinct rows (e.g. 33/16)
    do we also read a prefix in the last call. Commit each row exactly once.
    """
    count = (tokens + cap - 1) // cap
    feasible = tokens >= count * _STABLE_ROWS
    start = 0
    for remaining in reversed(range(count)):
        stop = min(start + cap, tokens - remaining * _STABLE_ROWS if feasible else tokens)
        read = min(start, stop - _STABLE_ROWS)
        yield read, start, stop
        start = stop


def _stable_norm(original_forward, x):
    # Small SM70 RMSNorm launches in this build use a different reduction.
    if (not x.is_cuda or x.ndim != 2 or x.shape[1] != 5376 or x.dtype != torch.float32
            or not x.is_contiguous() or torch.is_grad_enabled() or torch.__version__ != '2.8.0+cu128'):
        return False
    norm = getattr(original_forward, '__self__', original_forward)
    from .device_support import is_sm70_device
    return (isinstance(norm, torch.nn.RMSNorm) and tuple(norm.normalized_shape) == (5376,)
            and not norm._forward_hooks and not norm._forward_pre_hooks
            and not torch.nn.modules.module._global_forward_hooks
            and not torch.nn.modules.module._global_forward_pre_hooks and is_sm70_device(x.device))


def _rebalance(original_forward, x, cap):
    return (cap >= _STABLE_ROWS and x.shape[0] > cap and 0 < x.shape[0] % cap < _STABLE_ROWS
            and _stable_norm(original_forward, x))


def run_chunked_norm(original_forward, x, chunk_rows=CHUNK_ROWS, out=None):
    if out is None:
        out = torch.empty_like(x)
    if _rebalance(original_forward, x, chunk_rows):
        for read, start, stop in _stable_spans(x.shape[0], chunk_rows):
            part = original_forward(x[read:stop])
            out[start:stop].copy_(part if read == start else part[start-read:])
            del part
        return out
    for start in range(0, x.shape[0], chunk_rows):
        stop = min(start + chunk_rows, x.shape[0])
        part = original_forward(x[start:stop])
        out[start:stop].copy_(part)
        del part
    return out

def try_cached_norm(original_forward, x, reserve_bytes, free_bytes, cached_bytes, *,
                    acquire_from_graph=False, minimum_chunk=CHUNK_ROWS):
    """Try actual output storage without crediting aggregate cache as capacity.

    Both the pre-check and the fresh check after allocation retain the original
    driver reserve plus two tile temporaries. A fragmented cache or operator
    OOM returns to the validated bounded execution path after partial tensors are gone.
    """
    tokens, width = x.shape
    row_bytes = width * 4
    output_bytes = tokens * row_bytes
    slack = 2 * 1024 ** 2 + tokens * 8
    minimum_rows = min(tokens, minimum_chunk)
    minimum_free = reserve_bytes + slack + 2 * minimum_rows * row_bytes
    if (cached_bytes < output_bytes and not acquire_from_graph) or free_bytes < minimum_free:
        return (None, 0, 'ineligible')
    try:
        out = torch.empty_like(x)
        actual_free, _ = torch.cuda.mem_get_info(x.device)
        if actual_free < minimum_free:
            return (None, 0, 'reserve_declined')
        rows = min(tokens, (actual_free - reserve_bytes - slack) // (2 * row_bytes))
        if rows < tokens and rows >= 256:
            rows = rows // 256 * 256
        return (run_chunked_norm(original_forward, x, rows, out=out), rows, 'success')
    except torch.cuda.OutOfMemoryError:
        return (None, 0, 'resource_declined')

def make_bounded_norm(original_forward, stage='norm2'):

    def forward(self, x):
        if x.device.type != 'cuda' or x.dtype != torch.float32 or x.ndim != 2 or torch.is_grad_enabled():
            return original_forward(x)
        from ..memory.runtime_memory import request_cuda_headroom
        options = CURRENT_OPTIONS.get()
        if options is None:
            options = {}
        free, total = torch.cuda.mem_get_info(x.device)
        reserve = max(512 * 1024 ** 2, int(total * 0.04))
        tokens, width = x.shape
        rows = plan_rows(tokens, width, free, reserve)
        # A 1..15-row estimate can occur even when the existing graph has the
        # full output available. Verify real storage and the driver reserve
        # before admitting 16. Never round up a hard cap or an OOM retry.
        short = 0 < rows < _STABLE_ROWS <= tokens and _stable_norm(original_forward, x)
        minimum_chunk = _STABLE_ROWS if short else CHUNK_ROWS
        cached_result = None
        if rows == 0 or short:
            from ..memory.graph_capacity import active_primary_graph
            cached_bytes = max(0, torch.cuda.memory_reserved(x.device) - torch.cuda.memory_allocated(x.device))
            graph = active_primary_graph(x.device)
            cached_result, cached_rows, outcome = try_cached_norm(original_forward, x, reserve, free, cached_bytes,
                acquire_from_graph=graph is not None, minimum_chunk=minimum_chunk)
            if cached_result is not None:
                rows = cached_rows
        if cached_result is None and (rows == 0 or short):
            minimum = x.numel() * x.element_size() + 2 * min(tokens, minimum_chunk) * width * 4
            demand = minimum + reserve + 2 * 1024 ** 2 + tokens * 8
            result = request_cuda_headroom(x.device, options, reason=f'{stage}-plan', required_free_bytes=demand, minimum_reclaimable_mib=0, allow_vbar_release=True)
            rows = plan_rows(tokens, width, result['after']['free_bytes'], reserve)
            # A tight readout can leave too little driver space to
            # try even a graph-owned output. Reclaim may restore tile headroom
            # without making a second full activation fit outside the graph.
            # Retry only the check that was skipped, on the same live owner.
            if (rows == 0 and stage == 'norm2' and graph is not None and outcome == 'ineligible'
                    and _allow_graph_retry(options, x)
                    and result['after']['free_bytes'] > free and active_primary_graph(x.device) is graph):
                cached_result, rows, _ = try_cached_norm(
                    original_forward, x, reserve, result['after']['free_bytes'], 0, acquire_from_graph=True)
            if rows == 0:
                context = _pressure_context(x.device, graph, options, result)
                raise torch.cuda.OutOfMemoryError(f"H3 {stage} no admissible plan: tokens={tokens}, driver_free={result['after']['free_bytes']}, target={demand}, shortfall={max(0, demand - result['after']['free_bytes'])}{context}")
        if cached_result is not None:
            return cached_result

        def recover(next_rows, failure):
            LOGGER.warning('H3 %s resource retry: tokens=%d chunk_rows=%d reason=%s', stage, tokens, next_rows, failure)
            torch.cuda.empty_cache()
        return execute_with_recovery(original_forward, x, rows, recover)
    setattr(forward, MARKER, True)
    return forward

def _pressure_context(device, graph, options, result):
    # Diagnostics on rejected plans only. These pools may overlap. None of
    # their counters is credit towards admission or a reason to synchronize.
    try:
        from ..memory.runtime_memory import CONTROLLER_KEY
        from ..quantization.fp8_pages import ACTIVE
        snap = result['after']
        controller = options.get(CONTROLLER_KEY)
        stats = getattr(ACTIVE.get(), 'stats', {})
        fields = dict(layer=options.get('v100_h3_block_index'),
                      allocated=snap.get('allocated_bytes'), reserved=snap.get('reserved_bytes'),
                      reclaim=result.get('reason'), vbar_released=result.get('vbar_released_bytes', 0),
                      temporary_v_count=stats.get('temporary_value_allocations', 0),
                      window_reductions=stats.get('residual_window_reductions', 0))
        if graph is not None:
            fields['graph_physical'] = getattr(graph, 'physical_bytes', None)
            fields['graph_peak'] = getattr(graph, 'peak_used', None)
        if controller is not None:
            fields['vbar_loaded'] = controller.loaded_size(device)
        return ', ' + ', '.join(f'{k}={v}' for k,v in fields.items())
    except Exception:
        return ''

def _allow_graph_retry(options, x):
    if (options.get('v100_h3_patched_output_weights')
            and not options.get('v100_h3_dual_exact_attention_state')):
        return True
    from ..quantization.weight_profile import FP8_E4M3_PROFILE, INT8_CONVROT_PROFILE, WEIGHT_PROFILE_OPTION_KEY
    return (options.get(WEIGHT_PROFILE_OPTION_KEY) in (FP8_E4M3_PROFILE, INT8_CONVROT_PROFILE)
            and x.size(1) == 5376 and x.size(0) <= 8448
            and torch.cuda.current_device() == x.device.index
            and not torch.cuda.is_current_stream_capturing())
