"""Two-V100 exact and calibrated adaptive-Sol adapter for the main optimize node.

It composes with the validated H3 V100 mixed-precision patch and uses ComfyUI
once to prepare each FP8, W6A8 or INT8-ConvRot/LoRA
projection on the primary device, and then runs independent head shards on two
V100s.  All cross-device traffic is explicitly staged through pinned CPU RAM.
"""
from __future__ import annotations
import concurrent.futures
from contextlib import ExitStack
from dataclasses import dataclass, field
import logging
import math
import sys
import threading
import types
import torch
import torch.nn.functional as F
from ..quantization import fp8_output_projection as fp8_output
from ..native import io_native
from . import dual_io
from ..quantization.weight_profile import FP8_E4M3_PROFILE, INT8_CONVROT_PROFILE, W6A8_PROFILE, WINDOWED_VIDEO_PROFILES, dual_attention_decode_extra_bytes, weight_profile_from_options
from .dual_runtime import DualAdaptiveAdmission, HostMemory, OperationTransaction, system_host_memory, torch_device_memory, validate_dual_v100_pair
LOGGER = logging.getLogger('H3V100DualExactAttention')
OPTION_KEY = 'v100_h3_dual_exact_attention_state'
PATCH_MARKER = '_h3_v100_dual_exact_attention'
BLOCK_PATCH_MARKER = '_h3_v100_dual_exact_block'
SELECTED_BACKEND_KEY = 'v100_h3_selected_attention_backend'
LIFECYCLE_WRAPPER_KEY = 'v100_h3_dual_attention_lifecycle'
ADAPTIVE_BUDGET_POLICY_KEY = 'v100_h3_sol_adaptive_budget_policy'
WDDM_REBALANCE_MIN_TOKENS = 65536
WDDM_REBALANCE_MIN_HEAD_GAIN = 4
WDDM_REBALANCE_MIN_RECLAIMABLE_MIB = 512
WDDM_LEASE_MIN_DRIVER_FREE_MIB = 512
RESOURCE_REPROBES_PER_SAMPLE = 2
DEFAULT_DUAL_FLOOR = 16384
SXM2_16GB_FP8_FLOOR = 12800
SXM2_16GB_BASE_FLASH_FLOOR = 12400
# On the measured SXM2 pair a joint A8 readout pays off earlier than
# the merged floating projection. Never infer this from adapter names.
SXM2_16GB_W6_BASE_FLOOR = 12288
# Twenty-step Flash runs with staged inputs and native peer video returns.
SXM2_16GB_W6_NATIVE_FLOOR = 10000
SXM2_16GB_W6_PATCHED_FLOOR = 12800
_DUAL_RUN_LOCK = threading.Lock()
from .dual_runtime import _fatal_device_failure
from .dual_time_balance import TimeBalanceState

def _resource_failure(error):
    """Only allocation pressure may be retried on the next sample."""
    return isinstance(error, (MemoryError, torch.cuda.OutOfMemoryError)) or (isinstance(error, RuntimeError) and any((text in str(error).lower() for text in ('out of memory', "can't allocate memory", 'cannot allocate memory', 'cublas_status_alloc_failed', 'cuda error: memory allocation'))))

def _recoverable_probe_failure(error):
    if _fatal_device_failure(error):
        return False
    return _resource_failure(error) or isinstance(error, OSError) or (isinstance(error, RuntimeError) and any((text in str(error).lower() for text in ('invalid device ordinal', 'devices are busy or unavailable', 'device is busy', 'device is unavailable'))))

class _ProbeUnavailable(RuntimeError):
    pass

def _dual_performance_floor(weight_profile, *, options=None, model_patches=None):
    """Use measured speed floors only on the tested pair and allocator."""
    if weight_profile not in (FP8_E4M3_PROFILE, W6A8_PROFILE) or sys.platform != 'win32':
        return DEFAULT_DUAL_FLOOR
    try:
        if (torch.cuda.device_count() == 2
                and torch.cuda.get_allocator_backend().lower() == 'cudamallocasync'
                and all(torch.cuda.get_device_name(i).upper().endswith('V100-SXM2-16GB') for i in (0, 1))):
            if weight_profile == W6A8_PROFILE:
                if not isinstance(model_patches, dict):
                    return DEFAULT_DUAL_FLOOR
                if model_patches:
                    return SXM2_16GB_W6_PATCHED_FLOOR
                from . import dual_staging
                from ..attention.sol_attention import MODE_FLASH
                from ..quantization.video_w6_native import OPTION as W6_NATIVE
                if (isinstance(options, dict) and options.get(SELECTED_BACKEND_KEY) == MODE_FLASH
                        and options.get(dual_staging.OPTION, dual_staging.DEFAULT) and dual_staging.HALF_WIRE
                        and options.get(W6_NATIVE, True) and options.get('v100_h3_w6_shared_readout', True)):
                    return SXM2_16GB_W6_NATIVE_FLOOR
                return SXM2_16GB_W6_BASE_FLOOR
            from ..cache.h3_easycache import STATE_KEY as EASYCACHE_STATE_KEY
            from ..attention.sol_attention import MODE_FLASH
            if (options is not None and options.get(SELECTED_BACKEND_KEY) == MODE_FLASH
                    and EASYCACHE_STATE_KEY not in options and isinstance(model_patches, dict) and not model_patches):
                return SXM2_16GB_BASE_FLASH_FLOOR
            return SXM2_16GB_FP8_FLOOR
    except RuntimeError:
        pass
    return DEFAULT_DUAL_FLOOR

def _parse_secondary_device(value):
    text = str(value or 'auto').strip().lower()
    if text == 'auto':
        return None
    if text.startswith('cuda:'):
        text = text.split(':', 1)[1]
    try:
        index = int(text)
    except ValueError as error:
        raise ValueError("dual_gpu_secondary must be 'auto' or a CUDA device such as cuda:1") from error
    if index < 0:
        raise ValueError('dual_gpu_secondary CUDA index must be non-negative')
    return index

def available_secondary_device_options():
    """List visible compatible V100 devices, excluding ComfyUI's primary."""
    choices = ['auto']
    if not torch.cuda.is_available():
        return tuple(choices)
    primary_index = None
    try:
        import comfy.model_management as model_management
        primary = model_management.get_torch_device()
        if getattr(primary, 'type', None) == 'cuda':
            primary_index = primary.index
    except Exception:
        pass
    if primary_index is None:
        try:
            primary_index = int(torch.cuda.current_device())
        except Exception:
            primary_index = None
    for index in range(torch.cuda.device_count()):
        if primary_index is not None and int(index) == int(primary_index):
            continue
        try:
            capability = tuple(torch.cuda.get_device_capability(index))
            name = str(torch.cuda.get_device_name(index))
        except Exception:
            continue
        if capability == (7, 0) and 'V100' in name.upper():
            choices.append(f'cuda:{index}')
    return tuple(choices)

def qkv_head_rows(weight, start_head, stop_head, heads, head_dim):
    """Slice Q, K and V row groups for one contiguous head interval."""
    start_head = int(start_head)
    stop_head = int(stop_head)
    heads = int(heads)
    head_dim = int(head_dim)
    if weight.ndim != 2 or not 0 <= start_head < stop_head <= heads:
        raise ValueError('invalid QKV head interval')
    inner = heads * head_dim
    if int(weight.shape[0]) != 3 * inner:
        raise ValueError('QKV weight has incompatible row count')
    start = start_head * head_dim
    stop = stop_head * head_dim
    return torch.cat((weight[start:stop], weight[inner + start:inner + stop], weight[2 * inner + start:2 * inner + stop]), dim=0).contiguous()

def out_head_columns(weight, start_head, stop_head, heads, head_dim):
    """Slice output-projection columns for one contiguous head interval."""
    start_head = int(start_head)
    stop_head = int(stop_head)
    heads = int(heads)
    head_dim = int(head_dim)
    if weight.ndim != 2 or not 0 <= start_head < stop_head <= heads:
        raise ValueError('invalid output-projection head interval')
    if int(weight.shape[1]) != heads * head_dim:
        raise ValueError('output projection has incompatible column count')
    return weight[:, start_head * head_dim:stop_head * head_dim].contiguous()

class DualAttentionRetry(RuntimeError):
    """Tell the enclosing block to rebuild its disposable AdaLN input."""

    def __init__(self, failure_type, failure_message, *, partial_target_write, fallback, devices, on_recovery=None):
        super().__init__(f'{failure_type}: {failure_message}')
        self.failure_type = str(failure_type)
        self.failure_message = str(failure_message)
        self.partial_target_write = bool(partial_target_write)
        self.fallback = fallback
        self.devices = tuple((int(value) for value in devices))
        self.on_recovery = on_recovery

class _RetryWithResidualCheckpoint(RuntimeError):
    """Release the first normalized input before re-admitting the same block."""

class _DualAdmissionFallback(RuntimeError):
    """Leave the dual transaction before invoking the single-device path."""

class _PinnedPool:
    """One bounded host pool reused sequentially across transfer phases."""

    def __init__(self, input_chunk, query_chunk, hidden, weight_bytes, attention_slots=1):
        self.input_chunk = int(input_chunk)
        self.query_chunk = int(query_chunk)
        self.hidden = int(hidden)
        self.weight_bytes = int(weight_bytes)
        self.input = torch.empty((self.input_chunk, self.hidden), dtype=torch.float16, device='cpu', pin_memory=True)
        self.partial = torch.empty((self.query_chunk, self.hidden), dtype=torch.float32, device='cpu', pin_memory=True)
        self.attention_slots = max(1, int(attention_slots))
        self.partials = (self.partial,) + tuple(torch.empty_like(self.partial, pin_memory=True)
                                              for _ in range(self.attention_slots-1))
        self.raw = torch.empty(self.weight_bytes, dtype=torch.uint8, device='cpu', pin_memory=True)

    @property
    def allocated_bytes(self):
        return sum((int(value.numel()) * int(value.element_size()) for value in (self.input, *self.partials, self.raw)))

    def admits(self, input_chunk, query_chunk, hidden, weight_bytes):
        return bool(self.input_chunk >= int(input_chunk) and self.query_chunk >= int(query_chunk) and (self.hidden == int(hidden)) and (self.weight_bytes >= int(weight_bytes)))

    def raw_view(self, dtype, shape):
        elements = math.prod((int(value) for value in shape))
        bytes_needed = elements * torch.empty((), dtype=dtype).element_size()
        if bytes_needed > self.weight_bytes:
            raise RuntimeError('pinned raw staging view exceeds admitted pool')
        return self.raw[:bytes_needed].view(dtype).view(*shape)

def _prepared_weight_bytes(secondary_heads, hidden, head_dim):
    qkv = 3 * int(secondary_heads) * int(head_dim) * int(hidden) * 2
    out = int(hidden) * int(secondary_heads) * int(head_dim) * 4
    return max(qkv, out, 2 * int(head_dim) * 4)

def _rope_chunk_bytes(rope, input_chunk):
    if rope is None:
        return 0
    if rope.ndim < 2 or int(rope.shape[1]) <= 0:
        raise ValueError('dual H3 RoPE must have a positive token dimension')
    shape = [int(value) for value in rope.shape]
    shape[1] = min(shape[1], int(input_chunk))
    return math.prod(shape) * int(rope.element_size())

def _pool_matches_admission(pool, admission, hidden, head_dim, query_chunk, rope=None, *, sol_route=False, total_heads=56):
    """Check the reusable host pool against the final head split and RAM cap."""
    if pool is None or not admission.enabled:
        return False
    required = max(_prepared_weight_bytes(int(total_heads) if sol_route else admission.attention.secondary_units, hidden, head_dim), _rope_chunk_bytes(rope, admission.staging.input_chunk_tokens))
    return bool(pool.admits(admission.staging.input_chunk_tokens, query_chunk, hidden, required)
                and getattr(pool, 'attention_slots', 1) >= getattr(admission.staging, 'attention_slots', 1)
                and pool.allocated_bytes + getattr(admission.staging,'attention_extra_bytes',0) <= admission.staging.pinned_limit_bytes)

def _copy_via_host(source, destination, host_view):
    """Copy CUDA -> pinned CPU -> CUDA with no peer-device transfer."""
    if source.device.type != 'cuda' or destination.device.type != 'cuda':
        raise ValueError('host-staged transfer requires two CUDA tensors')
    if source.device == destination.device:
        raise ValueError('host-staged transfer requires distinct CUDA devices')
    host_view.copy_(source, non_blocking=True)
    torch.cuda.synchronize(source.device)
    destination.copy_(host_view, non_blocking=True)
    torch.cuda.synchronize(destination.device)

def _stage_tensor(source, destination_device, pool, *, use_input=False, options=None):
    shape = tuple((int(value) for value in source.shape))
    if use_input:
        if source.ndim != 2 or shape[1] != pool.hidden or shape[0] > pool.input_chunk:
            raise RuntimeError('activation staging view exceeds admitted pool')
        host = pool.input[:shape[0]]
    else:
        host = pool.raw_view(source.dtype, shape)
    destination = torch.empty(shape, dtype=source.dtype, device=destination_device)
    if not use_input and options is not None:
        from . import dual_staging
        pair = dual_staging.slots(pool, source, options)
        if pair is not None:
            dual_staging.stage_direct(source, destination, pair)
            return destination
    _copy_via_host(source, destination, host)
    return destination

def _peer_qkv(attention,weight,start,device,pool,options,plan):
    from ..quantization import fp8_shards
    heads=int(attention.heads)
    access=fp8_shards.request(attention.qkv_proj,weight,heads-start,device,options,plan)
    if access is None:
        source=weight if not start else qkv_head_rows(weight,start,heads,heads,int(attention.head_dim))
    else:source=access.missing(weight)
    new=None if source is None else _stage_tensor(source,device,pool,options=options)
    if access is None:return new
    result=access.combine(new)
    if access.previous and access.previous!=access.heads:torch.cuda.current_stream(device).synchronize()
    return result

def _stage_rope(rope, destination_device, pool, options=None):
    from ..attention import qkv_pipeline
    table,hit=qkv_pipeline.rope(rope,destination_device,options or {})
    if hit:return table.value
    destination = torch.empty_like(rope, device=destination_device)
    tokens = int(rope.shape[1])
    for start in range(0, tokens, pool.input_chunk):
        stop = min(tokens, start + pool.input_chunk)
        source = rope[:, start:stop].contiguous()
        shape = tuple((int(value) for value in source.shape))
        host = pool.raw_view(source.dtype, shape)
        _copy_via_host(source, destination[:, start:stop], host)
    if table is not None:
        table.value=destination
        qkv_pipeline.remember(table)
    return destination

def _stage_scaled_input(value, destination_device, pool, options=None):
    from . import dual_staging
    destination = torch.empty_like(value, dtype=torch.float16, device=destination_device)
    pair = dual_staging.slots(pool, value, options or {})
    if pair is not None:
        dual_staging.stage_direct(value, destination, pair)
        return destination
    tokens = int(value.shape[0])
    for start in range(0, tokens, pool.input_chunk):
        stop = min(tokens, start + pool.input_chunk)
        source = value[start:stop] if value.dtype == torch.float16 else value[start:stop].mul(1.0 / 16.0).half()
        _copy_via_host(source, destination[start:stop], pool.input[:stop - start])
        del source
    return destination

def _rms_norm_fp16(value, weight, epsilon):
    fp32 = value.float()
    return fp32.mul(torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + float(epsilon))).mul_(weight).half()

def _normalize_rope(q, k, rope, q_weight, k_weight, epsilon):
    from ..native import qk_native
    rot = int(rope.shape[-3]) * 2
    if qk_native.supports(q, k, rope, q_weight, k_weight, rot):
        return qk_native.rms_rope_split_half(q, k, rope, q_weight, k_weight, epsilon, rot, output_fp16=True)
    import comfy.quant_ops
    q, k = comfy.quant_ops.ck.rms_rope_split_half(q, k, rope, q_weight, k_weight, epsilon=float(epsilon), rot_dim=rot)
    return (q.half(), k.half())

def _local_qkv_chunk(attention, value, qkv_weight, q_weight, k_weight, rope, local_heads, *,
                     already_scaled, destinations=None, start=0, first_head=0):
    device = qkv_weight.device
    torch.cuda.set_device(device)
    head_dim = int(attention.head_dim)
    source = value
    if not already_scaled:
        source = source.mul(1.0 / 16.0).half()
    projected = F.linear(source, qkv_weight)
    width = int(local_heads) * head_dim
    if (destinations is not None and io_native.ENABLE_QKV and head_dim == 128
            and rope is not None and projected.dtype == torch.float16 and projected.ndim == 2
            and projected.size(1) == 3 * width and len(destinations) == 3
            and q_weight is not None and k_weight is not None):
        ops = io_native.qk_ops(device)
        if ops is not None and ops.qkv_out(projected, rope, q_weight, k_weight, *destinations,
                                           start, first_head, float(attention.q_norm.eps)):
            # The shard has already been written to the final [B,H,T,D] buffers.
            return None
    q, k, v = projected.split(width, dim=-1)
    count = int(value.shape[0])
    q = q.view(1, count, local_heads, head_dim).float()
    k = k.view(1, count, local_heads, head_dim).float()
    if rope is not None:
        q, k = _normalize_rope(q.contiguous(), k.contiguous(), rope.contiguous(), q_weight, k_weight, attention.q_norm.eps)
    else:
        q = _rms_norm_fp16(q, q_weight, attention.q_norm.eps)
        k = _rms_norm_fp16(k, k_weight, attention.k_norm.eps)
    q = q.transpose(1, 2).contiguous()
    k = k.transpose(1, 2).contiguous()
    v = v.view(1, count, local_heads, head_dim).transpose(1, 2).contiguous()
    del source, projected
    return (q, k, v)

def _local_qkv(attention, value, qkv_weight, q_weight, k_weight, rope, local_heads, query_chunk, *, already_scaled, outputs=None):
    device = qkv_weight.device
    torch.cuda.set_device(device)
    tokens = int(value.shape[0])
    head_dim = int(attention.head_dim)
    if outputs is None:
        q_out = torch.empty((1, local_heads, tokens, head_dim), dtype=torch.float16, device=device)
        k_out = torch.empty_like(q_out)
        v_out = torch.empty_like(q_out)
    else:
        q_out, k_out, v_out = outputs
        if any(t.shape != (1, local_heads, tokens, head_dim) or t.dtype != torch.float16 or t.device != device for t in outputs):
            raise RuntimeError('acquired QKV workspace does not match the execution plan')
    destinations = (q_out, k_out, v_out)
    for start in range(0, tokens, query_chunk):
        stop = min(tokens, start + query_chunk)
        chunk = _local_qkv_chunk(attention, value[start:stop], qkv_weight, q_weight, k_weight,
                                 None if rope is None else rope[:, start:stop], local_heads,
                                 already_scaled=already_scaled, destinations=destinations, start=start)
        if chunk is None:
            continue
        q, k, v = chunk
        del chunk
        q_out[:, :, start:stop].copy_(q)
        k_out[:, :, start:stop].copy_(k)
        v_out[:, :, start:stop].copy_(v)
        del q, k, v
    torch.cuda.synchronize(device)
    return (q_out, k_out, v_out)

def _local_audio(qkv, audio_ranges, heads, head_dim, key_chunk, max_query_chunk=512):
    if not audio_ranges:
        return ()
    from ..quantization.h3_mixed_precision import _streaming_audio_attention
    q, k, v = qkv
    return _streaming_audio_attention(q, k, v, audio_ranges, heads, head_dim, key_chunk=key_chunk, transformer_options=None, max_query_chunk=max_query_chunk)


def _release_exact_qkv_inputs(values):
    """Drop preparation-only references after both synchronized QKV workers.

    Q/K/V, FP32 audio and output weights belong to the next phase. Do not flush
    allocators or lower admission reserves based on reference release.
    """
    for key in ('weights', 'norms', 'x1', 'rope1'):
        values[key] = None

def _exact_audio_skip_ranges(audio_outputs, tokens):
    """Skip only complete query blocks covered by existing FP32 audio rows."""
    from ..attention.sol_calibration import _full_audio_query_block_ranges
    return tuple(((first * 64, min(last * 64, int(tokens))) for first, last in _full_audio_query_block_ranges([(start, stop) for start, stop, _out in audio_outputs or ()], tokens)))

class ExactVideoBatch:
    """Serve small projected ranges from a bounded batch of video attention rows."""
    min_batch_tokens = 131072

    def readout_group_limit(self, tokens):
        # Bound a launch by the measured 28-head, 140985-key workload.
        # The first video queries can occur before the first full batch.
        if tokens < self.min_batch_tokens:
            return 0
        return min(5, 5 * 28 * 140985 // (self.largest_head_shard * tokens))

    @classmethod
    def for_primary(cls, largest_head_shard, options, device):
        batch = cls(largest_head_shard, options)
        if getattr(batch, 'weighted', False):
            from ..memory.runtime_memory import route_reserver
            batch.reserve_route = route_reserver(device, options)
        return batch

    def __init__(self, largest_head_shard, options=None):
        self.largest_head_shard = largest_head_shard
        self.dense_readout = (weight_profile_from_options(options) in WINDOWED_VIDEO_PROFILES
                              and not options.get('v100_h3_image_no_audio')
                              and not options.get('v100_h3_token_refiner_attention'))
        self.rows = None
        self.start = 0
        self.groups = None

    def overlap_return(self, primary_heads, query_chunk):
        # Smaller primary shards can finish their projection before the return DMA.
        return self.dense_readout and query_chunk == 2048 and primary_heads == self.largest_head_shard

    def take(self, ops, qkv, start, stop, tokens, scale, audio_outputs):
        count = stop - start
        if self.rows is not None:
            offset = start - self.start
            if 0 <= offset and offset + count <= len(self.rows):
                result = self.rows[offset:offset + count]
                if stop == self.start + len(self.rows):
                    self.rows = None
                return result
            self.rows = None
        if tokens < self.min_batch_tokens or count != 2048 or self.groups == 0:
            return None
        q = qkv[0]
        if self.groups is None:
            heads = q.shape[1]
            self.groups = self.readout_group_limit(tokens)
            bytes_per_group = count * heads * (2 * q.shape[-1] + 4)
            headroom = max(0, torch.cuda.mem_get_info(q.device)[0] - 512 * 1024**2)
            self.groups = min(self.groups, headroom // bytes_per_group)
            if self.groups < 2:
                self.groups = 0
                return None
        end = min(tokens, start + self.groups * count)
        for a, b, _ in audio_outputs or ():
            if stop <= a < end:
                end = start + (a - start) // count * count
        if end <= stop:
            return None
        while True:
            try:
                output, _ = ops.sol_dense_rect(*qkv, start, end-start, tokens, scale)
                break
            except torch.cuda.OutOfMemoryError:
                # Keep the same head shard and respect any audio boundary.
                smaller = (end - start - 1) // count
                if smaller < 2:
                    self.groups = 0
                    return None
                self.groups = smaller
                end = start + smaller * count
        if output.dtype != torch.float16:
            self.groups = 0
            return None
        self.start = start
        self.rows = output.transpose(1, 2).reshape(end-start, -1)
        return self.rows[:count]


def _local_range(ops, qkv, out_weight, start, stop, tokens, scale, audio_outputs, *, audio_skip_ranges=None, video_batch=None):
    from ..quantization.h3_mixed_precision import _replace_streamed_audio_rows
    q, k, v = qkv
    if audio_skip_ranges is None:
        audio_skip_ranges = _exact_audio_skip_ranges(audio_outputs, tokens)
    skipped = [(max(int(start), first), min(int(stop), last)) for first, last in audio_skip_ranges if first < stop and last > start]
    half_source = True
    if not skipped:
        video_only = not any(a < stop and b > start for a, b, _ in audio_outputs or ())
        prepared_video = video_only and isinstance(out_weight, fp8_output.Prepared)
        # Keep the original half values on the wire only for unprojected
        # peer video. Mixed audio and the projected sums still require FP32.
        from . import dual_staging
        peer_video = (video_only and dual_staging.HALF_WIRE and
                      isinstance(out_weight, fp8_output.HeadRows) and out_weight.readout is None)
        if video_batch is not None and video_only:
            dense_readout = video_batch.dense_readout and type(out_weight) is torch.Tensor and out_weight.dtype == torch.float32
            if prepared_video or dense_readout or isinstance(out_weight, fp8_output.HeadRows):
                flat = video_batch.take(ops, qkv, start, stop, tokens, scale, audio_outputs)
                if flat is not None:
                    if peer_video and flat.dtype == torch.float16:
                        return flat
                    rows = flat if prepared_video else flat.float()
                    return fp8_output.project(rows, out_weight, int(start), (), half_source=True)
        out, lse = ops.sol_dense_rect(q, k, v, int(start), int(stop - start), int(tokens), float(scale))
        del lse
        half_source = out.dtype == torch.float16
        flat = out.permute(0, 2, 1, 3).reshape(stop - start, -1)
        if half_source and peer_video:
            return flat
        if half_source and prepared_video:
            return fp8_output.project(flat, out_weight, int(start), (), half_source=True)
        flat = flat.float()
    else:
        flat = torch.empty((stop - start, q.shape[1] * q.shape[3]), dtype=torch.float32, device=q.device)
        cursor = int(start)
        for first, last in (*skipped, (int(stop), int(stop))):
            if cursor < first:
                out, lse = ops.sol_dense_rect(q, k, v, cursor, first - cursor, int(tokens), float(scale))
                half_source = half_source and out.dtype == torch.float16
                flat[cursor - start:first - start].copy_(out.permute(0, 2, 1, 3).reshape(first - cursor, -1))
                del out, lse
            cursor = last
    _replace_streamed_audio_rows(flat, int(start), audio_outputs)
    return fp8_output.project(flat, out_weight, int(start), ((a, b) for a, b, _ in audio_outputs or ()), half_source=half_source)

def _local_sol_stream(qkv, sol_config):
    """Build one head-local corrected Sol stream on its owning device."""
    from ..attention.sol_range import run_fused_sol_active
    q, k, v = qkv
    torch.cuda.set_device(q.device)
    router=sol_config.get('adaptive_router')
    if router is not None:return router.start_stream(q,k,v,sol_config)
    return run_fused_sol_active(q, k, v, tau=float(sol_config['tau']), prefix_stop=int(sol_config['prefix_stop']), scale=float(sol_config['scale']), stream_output=True, stream_chunk_tokens=int(sol_config['stream_chunk_tokens']), memory_limit_mib=int(sol_config['memory_limit_mib']), audio_ranges=tuple(sol_config['audio_ranges']), audio_overwrite_active=bool(sol_config['audio_overwrite_active']), route_builder=sol_config.get('route_builder'), route_context=sol_config.get('route_context'))

def _local_sol_next(stream_iterator, out_weight, audio_outputs):
    """Consume and project one corrected Sol range on the local device."""
    from ..quantization.h3_mixed_precision import _replace_streamed_audio_rows
    torch.cuda.set_device(out_weight.device)
    start, out, lse = next(stream_iterator)
    count = int(out.shape[2])
    half_source = out.dtype == torch.float16
    flat = out.permute(0, 2, 1, 3).reshape(count, -1).float()
    del out, lse
    _replace_streamed_audio_rows(flat, int(start), audio_outputs)
    return (int(start), fp8_output.project(flat, out_weight, int(start), ((a, b) for a, b, _ in audio_outputs or ()), half_source=half_source))

def _inference_worker(function, *args, **kwargs):
    """Restore PyTorch inference mode inside executor threads."""
    with torch.inference_mode():
        return function(*args, **kwargs)


@dataclass
class DualExactAttentionState:
    secondary_index: int | None = None
    performance_floor_tokens: int = DEFAULT_DUAL_FLOOR
    query_chunk: int = 2048
    weight_profile: str = FP8_E4M3_PROFILE
    _pool: _PinnedPool | None = field(default=None, init=False, repr=False)
    _executor: concurrent.futures.ThreadPoolExecutor = field(default_factory=lambda: concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix='h3-dual-v100'), init=False, repr=False)
    _graph_executor: concurrent.futures.ThreadPoolExecutor = field(default_factory=lambda: concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='h3-dual-graph-owner'), init=False, repr=False)
    _lock: threading.Lock = field(default_factory=lambda: _DUAL_RUN_LOCK, init=False, repr=False)
    _disabled_signatures: set = field(default_factory=set, init=False, repr=False)
    _transient_local: threading.local = field(default_factory=threading.local, init=False, repr=False)
    _validated_secondaries: dict[tuple[int, int | None], tuple[int, ...]] = field(default_factory=dict, init=False, repr=False)
    adaptive_budget_controller: object | None = field(default=None, init=False, repr=False)
    range_pipeline_enabled: bool = True
    range_profile_enabled: bool = True
    range_phase_records: list = field(default_factory=list, init=False, repr=False)
    timed_balance_enabled: bool = True
    time_balance: object = field(default_factory=TimeBalanceState, init=False, repr=False)
    _sol_head_scopes: dict = field(default_factory=dict,init=False,repr=False)
    last_head_splits: dict = field(default_factory=dict,init=False,repr=False)
    checkpoint_shapes: set = field(default_factory=set,init=False,repr=False)
    checkpoint_failed_shapes: set = field(default_factory=set,init=False,repr=False)
    active_residual_checkpoint: object | None = field(default=None,init=False,repr=False)
    # Preserve the healthy block; recover only admitted root residual pressure.
    residual_checkpoint_enabled: bool = True
    _root_residual_owned: bool = field(default=False,init=False,repr=False)

    def begin_sample(self):
        self.range_phase_records.clear()
        self.time_balance.reset()
        self._sol_head_scopes.clear();self.last_head_splits.clear()
        self.checkpoint_shapes.clear();self.checkpoint_failed_shapes.clear()
        if self.adaptive_budget_controller is not None:self.adaptive_budget_controller.reset()
        self._transient_local.residual_slot = None
        self._transient_local.pending_residual = 0
        self._transient_local.failures = set()
        self._transient_local.resource_reprobes = {}
        self._transient_local.admission_warnings = set()
        self._transient_local.cache_recovery_backoff = {}
        self._transient_local.wddm_rebalance_attempted = set()
        self._transient_local.wddm_balanced_leases = {}

    def sol_stream_configs(self,config,primary,secondary,primary_heads,secondary_heads,*,graph_owned=False):
        if self.adaptive_budget_controller is None:return (dict(config),dict(config))
        return self.adaptive_budget_controller.configs(config,primary,secondary,primary_heads,secondary_heads,graph_owned=graph_owned)

    def range_timing(self, device, options):
        from .dual_range_pipeline import PhaseTiming
        if self.range_profile_enabled and options.get('v100_h3_block_index') in (2, 24, 32):
            return PhaseTiming(device)
        return None

    def record_range_timing(self, report, tokens, heads, options, *, sol_config=None, devices=None):
        if report is None:return
        kind = 'exact'
        if sol_config is not None:
            routers = [] if self.adaptive_budget_controller is None else list(self.adaptive_budget_controller.routers.values())
            context=sol_config.get('route_context',{})
            kind = 'adaptive' if routers and all(r.admitted and r.status=='ready'
                and context.get('step_index')!=r.calibration_step and r.budget.last_route_kind=='adaptive' for r in routers) else 'base-sol'
        context = {} if sol_config is None else sol_config.get('route_context', {})
        from ..attention.sol_calibration import STATE_KEY
        sol_state = options.get(STATE_KEY)
        step=context.get('step_index',getattr(sol_state,'current_step',None))
        if step is None:step=self.time_balance.step
        cost_context=self.time_balance.context(devices,tokens,5376,sol_config is not None,
            None if sol_config is None else float(sol_config['tau']),None if sol_config is None else int(sol_config['prefix_stop']),self.active_residual_checkpoint is not None)
        report.update(tokens=int(tokens), split=list(heads), kind=kind,
            block=int(options['v100_h3_block_index']), step=context.get('step_index',getattr(sol_state,'current_step',None)),
            # A single host slot forces blocking returns; never train the split on those timings.
            pipeline=bool(self.range_pipeline_enabled and getattr(self._pool, 'attention_slots', 2) > 1),cost_context=cost_context,
            checkpoint_bytes=0 if self.active_residual_checkpoint is None else self.active_residual_checkpoint.nbytes,
            checkpoint_d2h_ms=0. if self.active_residual_checkpoint is None else self.active_residual_checkpoint.backup_copy_ms)
        if sol_config is None and devices is not None:
            from .dual_time_balance import measured_route
            report['route'] = measured_route(options, devices, heads, tokens)
        self.range_phase_records.append(report)
        if self.timed_balance_enabled:self.time_balance.observe(report)

    def _range_cost_requirements(self,primary,tokens,hidden,options,sol_config,*,total=56,minimum=19):
        if options.get('v100_h3_block_index')==0:self.time_balance.step+=1
        if not self.timed_balance_enabled or not self.range_pipeline_enabled:return {}
        indices=self._validated_secondaries.get((int(primary),self.secondary_index),())
        if len(indices)!=1:return {}
        from ..attention.sol_calibration import STATE_KEY
        sol_state=options.get(STATE_KEY)
        step=getattr(sol_state,'current_step',None)
        if step is None:step=self.time_balance.step
        context=self.time_balance.context((int(primary),indices[0]),tokens,hidden,sol_config is not None,
            None if sol_config is None else float(sol_config['tau']),None if sol_config is None else int(sol_config['prefix_stop']),self.active_residual_checkpoint is not None)
        costs=self.time_balance.costs(context,step)
        from .dual_time_balance import range_requirements
        exact = sol_config is None and self.active_residual_checkpoint is None
        incumbent = None
        if costs and exact:
            from .dual_time_balance import _prefer
            incumbent, hold = self.time_balance.timing_guard(context, total, minimum, costs)
            if hold:
                return _prefer(incumbent, total)
        return range_requirements(costs,(int(primary),indices[0]),tokens,total,minimum,
                                  options if exact else {}, incumbent=incumbent)

    @staticmethod
    def _sol_scope_key(primary,tokens,hidden,sol_config):
        if sol_config is None or not sol_config.get('adaptive_enabled'):return None
        context=sol_config.get('route_context') or {}
        return (int(primary),int(tokens),int(hidden),float(sol_config['tau']),int(sol_config['prefix_stop']),context.get('step_index'))

    def should_checkpoint_root(self,x):
        from .dual_residual_checkpoint import eligible_root
        key=(int(x.device.index),tuple(x.shape)) if x.device.type=='cuda' else None
        if not self.residual_checkpoint_enabled or not self._root_residual_owned or not eligible_root(x) or self._lock.locked():return False
        if key in self.checkpoint_failed_shapes:return False
        # An unequal split may deliberately favor the faster card. It alone
        # cannot justify a multi-GiB backup or replace the measured split.
        return key in self.checkpoint_shapes

    def try_residual_checkpoint(self,x,gate,segments,options):
        from .dual_residual_checkpoint import ResidualCheckpoint
        if not self.should_checkpoint_root(x):return None
        key=(int(x.device.index),tuple(x.shape))
        from ..memory.graph_capacity import active_primary_graph,acquire as acquire_workspace
        if active_primary_graph(x.device) is None:return None
        from ..attention.sol_attention import MODE_SOL
        if options.get(SELECTED_BACKEND_KEY)==MODE_SOL:
            from ..attention.fused_sol_speed import STATE_KEY,dual_high_level_route,DUAL_ROUTE_EXACT
            if dual_high_level_route(options.get(STATE_KEY),options,x.shape[0])[0]!=DUAL_ROUTE_EXACT:return None
        from ..quantization.h3_mixed_precision import AUDIO_RANGES_OPTION_KEY
        audio=options.get(AUDIO_RANGES_OPTION_KEY,())
        requirements=dict(query_chunk=self.query_chunk,active_phases=('attention',),sol_route=False,
            audio_rows=sum(max(0,int(b)-int(a)) for a,b in audio),audio_key_chunk=int(options.get('v100_h3_qkv_chunk_tokens',1024)),
            host_attention_slots=2,attention_minimum_heads=19,attention_residual_backup_bytes=x.numel()*x.element_size())
        if self.weight_profile in (INT8_CONVROT_PROFILE, W6A8_PROFILE):
            requirements['attention_decode_extra_bytes']=dual_attention_decode_extra_bytes(self.weight_profile,heads=56,head_dim=128,hidden=x.shape[1])
        # Reuse only storage from a completed block in this sample. Always
        # overwrite its contents, including when the same LoRA is selected.
        local = self._transient_local
        slot = getattr(local, 'residual_slot', None)
        local.residual_slot = None
        backup = None
        if slot is not None and slot[0] == key:
            _, backup, ready = slot
            ready.synchronize()
        del slot
        size = requirements['attention_residual_backup_bytes']
        local.pending_residual = size if backup is not None else 0
        try:
            host = self._host_snapshot()
            _, usable, pin_limit = host.limits()
            if usable < size:
                raise torch.cuda.OutOfMemoryError('H3 residual exceeds available host memory')
            # Charge head staging separately. A pageable slot stays pageable
            # for this sample; avoid a fresh pin allocation when RAM is tight.
            # A new large pinned allocation can round up to the next power
            # of two. Only the logical bytes are credited on revalidation.
            # Keep an allowance for the workspace acquired before Norm1.
            if backup is None:
                padding = (1 << (size - 1).bit_length()) - size
                pin_limit = min(pin_limit, max(0, usable - padding - size) // 5)
            pageable = ((backup is not None and not backup.is_pinned())
                        or pin_limit < size + (160 << 20))
            if pageable and backup is not None and backup.is_pinned():
                backup = None
                local.pending_residual = 0
            while True:
                if pageable:
                    requirements['attention_pageable_backup'] = True
                selected,workspace,planned=acquire_workspace(self,x.device.index,x.shape[0],x.shape[1],128,options,requirements)
                if workspace is not None:
                    requirements = planned
                    break
                if pageable or self._host_snapshot().limits()[2] >= size + (384 << 20):
                    return None
                backup = None
                local.pending_residual = 0
                pageable = True
        finally:
            local.pending_residual = 0
        try:
            retry_pageable = False
            try:
                checkpoint=ResidualCheckpoint(x,gate,segments,backup=backup,pinned=not pageable)
            except Exception as exc:
                if pageable or backup is not None or _fatal_device_failure(exc) or not _resource_failure(exc):
                    raise
                retry_pageable = True
            if retry_pageable:
                if system_host_memory().limits()[1] < size + (384 << 20):
                    raise torch.cuda.OutOfMemoryError('insufficient host memory for pageable residual')
                requirements['attention_pageable_backup'] = True
                checkpoint = ResidualCheckpoint(x,gate,segments,pinned=False)
        except Exception as error:
            from ..memory.graph_workspace import release_secondary
            release_secondary(self,getattr(workspace,'secondary',None))
            if _fatal_device_failure(error):raise
            self.checkpoint_failed_shapes.add(key)
            LOGGER.warning('H3 residual checkpoint unavailable; original block retained: %s',type(error).__name__)
            return None
        self.checkpoint_shapes.add(key)
        checkpoint.prepared_workspace=(selected,workspace,requirements)
        checkpoint.workspace_state=self
        return checkpoint

    def _warn_admission_fallback(self, tokens, mode, reason):
        warned = getattr(self._transient_local, 'admission_warnings', None)
        if warned is None:
            warned = self._transient_local.admission_warnings = set()
        key = (int(tokens), mode)
        if key not in warned:
            warned.add(key)
            LOGGER.warning('H3 dual attention using single-device fallback: '
                           'tokens=%d mode=%s reason=%s. Further identical warnings '
                           'are suppressed for this sample.', int(tokens), mode, reason)

    def _base_bypass_reason(self, x, transformer_options):
        from ..attention.sol_attention import MODE_FLASH, MODE_SOL
        if x.device.type != 'cuda':
            return 'not-cuda'
        if x.device.index is None:
            return 'missing-device-index'
        if x.dtype != torch.float32:
            return 'non-fp32-input'
        if torch.is_grad_enabled():
            return 'grad-enabled'
        if int(x.shape[0]) < int(self.performance_floor_tokens):
            return 'below-performance-floor'
        if transformer_options.get(SELECTED_BACKEND_KEY) not in (MODE_FLASH, MODE_SOL):
            return 'backend-not-supported'
        return None

    def _transient_failures(self):
        if not hasattr(self._transient_local, 'failures'):
            self._transient_local.failures = set()
        return self._transient_local.failures

    def _failure_key(self, primary, secondary, tokens, hidden, sol_route):
        return (int(primary), int(secondary), int(tokens), int(hidden), 'sol_sparse' if sol_route else 'exact')

    def _quarantine(self, key, error, *, preflight=False):
        transient = _resource_failure(error) or (preflight and _recoverable_probe_failure(error))
        target = self._transient_failures() if transient else self._disabled_signatures
        target.add(key)
        retries = getattr(self._transient_local, 'resource_reprobes', {})
        if key in retries:
            retries[key] = (retries[key][0], None)  # Invalidate older recovery.
        if not preflight and _resource_failure(error):
            if not hasattr(self._transient_local, 'resource_reprobes'):
                self._transient_local.resource_reprobes = {}
            retries = self._transient_local.resource_reprobes
            count = retries.get(key, (0, None))[0] + 1
            ticket = object()
            retries[key] = (count, ticket)
            if count <= RESOURCE_REPROBES_PER_SAMPLE:
                # Captures metadata only. No CUDA traceback/target survives here.
                return lambda: self._allow_resource_reprobe(key, ticket)
        return None

    def _allow_resource_reprobe(self, key, ticket):
        """A completed fallback block permits fresh admission, never a bypass."""
        retries = getattr(self._transient_local, 'resource_reprobes', {})
        count, current = retries.get(key, (0, None))
        if (current is not ticket or key in self._disabled_signatures
                or key not in self._transient_failures()):
            return False
        retries[key] = (count, None)  # Consume once; keep the sample-wide budget.
        self._transient_failures().discard(key)
        return True

    def _host_snapshot(self):
        live = system_host_memory()
        owned = 0 if self._pool is None else self._pool.allocated_bytes
        if self.active_residual_checkpoint is not None:
            owned += self.active_residual_checkpoint.nbytes
        else:
            owned += getattr(self._transient_local, 'pending_residual', 0)
        return HostMemory(live.total_bytes, min(live.total_bytes, live.available_bytes + owned), live.reserve_bytes)

    def _runtime(self, primary, secondary, snapshots, host):
        remaining = dict(snapshots)
        initial_host = [host]

        def gpu_snapshot(index):
            cached = remaining.pop(int(index), None)
            return cached if cached is not None else torch_device_memory(index)

        def host_snapshot():
            return initial_host.pop() if initial_host else self._host_snapshot()
        return DualAdaptiveAdmission(primary, secondary, performance_floor_tokens=self.performance_floor_tokens, gpu_snapshot=gpu_snapshot, host_snapshot=host_snapshot)

    def _select_admission(self, primary_index, tokens, hidden, **requirements):
        """Rank complete feasible plans, sharing one initial GPU/RAM snapshot."""
        primary_index = int(primary_index)
        primary_memory = torch_device_memory(primary_index)
        probe_errors = []
        cache_key = (primary_index, self.secondary_index)
        eligible_indices = self._validated_secondaries.get(cache_key)
        if eligible_indices is None:
            eligible = []
            requested = range(torch.cuda.device_count()) if self.secondary_index is None else (int(self.secondary_index),)
            for index in requested:
                if index == primary_index:
                    continue
                try:
                    accepted, _receipt = validate_dual_v100_pair(primary_index, index)
                except Exception as error:
                    if not _recoverable_probe_failure(error):
                        raise
                    probe_errors.append(f'cuda:{index}: {type(error).__name__}')
                    continue
                if accepted:
                    eligible.append(int(index))
            eligible_indices = tuple(eligible)
            if not probe_errors:
                self._validated_secondaries[cache_key] = eligible_indices
        candidates = []
        blocked = False
        host = None
        for index in eligible_indices:
            failure_key = self._failure_key(primary_index, index, tokens, hidden, requirements.get('sol_route', False))
            if failure_key in self._disabled_signatures or failure_key in self._transient_failures():
                blocked = True
                continue
            try:
                secondary_memory = torch_device_memory(index)
            except Exception as error:
                if not _recoverable_probe_failure(error):
                    raise
                probe_errors.append(f'cuda:{index}: {type(error).__name__}')
                continue
            if host is None:
                host = self._host_snapshot()
            runtime = self._runtime(primary_index, index, {primary_index: primary_memory, index: secondary_memory}, host)
            admission = runtime.prepare(tokens, **requirements)
            plan = admission.attention
            rank = (not admission.enabled, max(0, -plan.primary_margin_bytes) + max(0, -plan.secondary_margin_bytes), max(plan.primary_units, plan.secondary_units), -min(plan.primary_margin_bytes / max(1, primary_memory.total_bytes), plan.secondary_margin_bytes / max(1, secondary_memory.total_bytes)), index)
            candidates.append((rank, runtime, admission))
        if candidates:
            _rank, runtime, admission = min(candidates, key=lambda item: item[0])
            return (runtime, admission, None)
        if probe_errors:
            raise _ProbeUnavailable('; '.join(probe_errors))
        return (None, None, 'signature-disabled-from-prior-failure' if blocked else 'no-secondary-v100')

    def _cache_recovery_backoff(self):
        if not hasattr(self._transient_local, 'cache_recovery_backoff'):
            self._transient_local.cache_recovery_backoff = {}
        return self._transient_local.cache_recovery_backoff

    @staticmethod
    def _cache_recovery_key(admission, tokens, requirements):
        return (admission.primary.index, admission.secondary.index, int(tokens), bool(requirements.get('sol_route', False)))

    def _recover_primary_admission_cache(self, admission, options, tokens, requirements):
        """Try shared allocator reclaim only to rescue a rejected dual plan.

        Cached bytes are a feasibility hint, never an admission. No VBAR
        eviction, extra synchronization, or retries to improve an admitted
        head split. Both GPUs and host staging must fit before trying a trim.
        """
        from ..memory.runtime_memory import POLICY_KEY, H3RuntimeMemoryPolicy, _runtime_state, memory_snapshot, request_cuda_headroom
        if not isinstance(options.get(POLICY_KEY), H3RuntimeMemoryPolicy) or admission.enabled or admission.reason != 'no-two-device-capacity':
            return False
        plan = admission.attention
        if plan.primary_margin_bytes >= 0 or plan.secondary_margin_bytes < 0:
            return False
        primary, secondary = (admission.primary, admission.secondary)
        device = torch.device('cuda', primary.index)
        snapshot = memory_snapshot(device)
        target = int(plan.primary_required_bytes + plan.primary_reserve_bytes)
        deficit = max(0, target - int(snapshot['free_bytes']))
        if not deficit:
            return True
        reclaimable = int(snapshot['reclaimable_bytes'])
        if reclaimable < deficit:
            return False
        from dataclasses import replace
        potential_primary = replace(primary, free_bytes=min(int(snapshot['total_bytes']), int(snapshot['free_bytes']) + reclaimable))
        potential = self._runtime(primary.index, secondary.index, {primary.index: potential_primary, secondary.index: secondary}, admission.host).prepare(tokens, **requirements)
        if not potential.enabled:
            return False
        memory_state = _runtime_state(options)
        backoff = self._cache_recovery_backoff()
        key = self._cache_recovery_key(admission, tokens, requirements)
        remaining = backoff.get(key, 0)
        if remaining > 0:
            backoff[key] = remaining - 1
            return False
        backoff[key] = max(0, int(options[POLICY_KEY].cooldown_checks))
        result = request_cuda_headroom(device, options, reason='dual-admission-cache', snapshot=snapshot, required_free_bytes=target, minimum_reclaimable_mib=0, demand_bypass_cooldown=False, honor_cooldown=False, allow_vbar_release=False)
        if not result.get('performed'):
            return False
        return True

    def _wddm_rebalance_attempted(self):
        if not hasattr(self._transient_local, 'wddm_rebalance_attempted'):
            self._transient_local.wddm_rebalance_attempted = set()
        return self._transient_local.wddm_rebalance_attempted

    def _balanced_lease_key(self, primary, tokens, hidden, requirements):
        return (
            int(primary), int(tokens), int(hidden), self.weight_profile,
            int(requirements.get('query_chunk', self.query_chunk)),
            int(requirements.get('audio_rows', 0)),
            int(requirements.get('audio_key_chunk', 0)),
            int(requirements.get('attention_decode_extra_bytes', 0)),
        )

    def _balanced_leases(self):
        if not hasattr(self._transient_local, 'wddm_balanced_leases'):
            self._transient_local.wddm_balanced_leases = {}
        return self._transient_local.wddm_balanced_leases

    def _remember_balanced_lease(self, selected, primary, tokens, hidden, requirements):
        """Lease only a balanced exact plan that completed successfully."""
        runtime, admission, _reason = selected
        if runtime is None or admission is None or not admission.enabled:
            return
        plan = admission.attention
        if (
            bool(requirements.get('sol_route'))
            or int(tokens) < WDDM_REBALANCE_MIN_TOKENS
            or int(plan.primary_units) != int(plan.secondary_units)
        ):
            return
        key = self._balanced_lease_key(primary, tokens, hidden, requirements)
        self._balanced_leases()[key] = selected

    def _drop_balanced_lease(self, primary, tokens, hidden, requirements):
        key = self._balanced_lease_key(primary, tokens, hidden, requirements)
        self._balanced_leases().pop(key, None)

    def _validated_balanced_lease(
        self, primary, tokens, hidden, head_dim, rope, total_heads, requirements
    ):
        """Reuse a proven same-shape plan while allocator-owned capacity remains.

        Driver-free memory alone drops after PyTorch caches recurring QKV/range
        workspaces.  A completed plan proves those shapes can execute.  The
        lease still checks current driver-free plus reclaimable allocator bytes,
        the secondary's live capacity, the pinned pool, and a hard free floor.
        """
        from .dual_time_balance import preferred_heads
        if requirements.get('attention_preferred_heads') is not None:
            return None
        if preferred_heads(total_heads,int(requirements.get('attention_minimum_heads',19)),
                requirements.get('attention_cost_ms_per_head'),requirements.get('attention_cost_ms_fixed')) is not None:
            return None
        if bool(requirements.get('sol_route')) or int(tokens) < WDDM_REBALANCE_MIN_TOKENS:
            return None
        key = self._balanced_lease_key(primary, tokens, hidden, requirements)
        selected = self._balanced_leases().get(key)
        if selected is None:
            return None
        runtime, admission, _reason = selected
        plan = admission.attention
        if not _pool_matches_admission(
            self._pool, admission, hidden, head_dim, self.query_chunk, rope,
            sol_route=False, total_heads=total_heads,
        ):
            self._balanced_leases().pop(key, None)
            return None
        try:
            from ..memory.runtime_memory import memory_snapshot
            primary_snapshot = memory_snapshot(torch.device('cuda', int(primary)))
            secondary_memory = torch_device_memory(runtime.secondary_index)
            host = self._host_snapshot()
        except Exception as error:
            if not _recoverable_probe_failure(error):
                raise
            self._balanced_leases().pop(key, None)
            return None
        primary_effective = int(primary_snapshot['free_bytes']) + int(primary_snapshot['reclaimable_bytes'])
        primary_needed = int(plan.primary_required_bytes) + int(plan.primary_reserve_bytes)
        secondary_needed = int(plan.secondary_required_bytes) + int(plan.secondary_reserve_bytes)
        driver_floor = max(
            WDDM_LEASE_MIN_DRIVER_FREE_MIB * 1024 ** 2,
            int(primary_snapshot['total_bytes']) * 3 // 100,
        )
        _, host_usable, host_limit = host.limits()
        valid = (
            int(primary_snapshot['free_bytes']) >= driver_floor
            and primary_effective >= primary_needed
            and int(secondary_memory.free_bytes) >= secondary_needed
            and host_usable >= int(admission.staging.required_bytes)
            and int(admission.staging.required_bytes) <= host_limit
        )
        if not valid:
            self._balanced_leases().pop(key, None)
            return None
        return selected

    def _rebalance_admitted_exact_cache(self, selected, options, tokens, hidden, requirements):
        """Reclaim inactive primary cache once when it materially improves exact balance.

        This is a WDDM performance optimization, not a capacity escape hatch.
        The existing admitted plan remains valid throughout.  It never releases
        DynamicVRAM pages, changes reserves, or retries repeatedly within one
        sampler segment.
        """
        runtime, admission, _reason = selected
        if runtime is None or admission is None or not admission.enabled:
            return selected
        if bool(requirements.get('sol_route')) or int(tokens) < WDDM_REBALANCE_MIN_TOKENS:
            return selected
        plan = admission.attention
        if plan.primary_units >= plan.secondary_units:
            return selected
        current_bottleneck = max(int(plan.primary_units), int(plan.secondary_units))
        key = self._cache_recovery_key(admission, tokens, requirements)
        attempted = self._wddm_rebalance_attempted()
        if key in attempted:
            return selected
        from ..memory.runtime_memory import POLICY_KEY, H3RuntimeMemoryPolicy, memory_snapshot, request_cuda_headroom
        policy = options.get(POLICY_KEY)
        if not isinstance(policy, H3RuntimeMemoryPolicy):
            return selected
        primary, secondary = admission.primary, admission.secondary
        device = torch.device('cuda', primary.index)
        snapshot = memory_snapshot(device)
        reclaimable = int(snapshot['reclaimable_bytes'])
        minimum_reclaimable = WDDM_REBALANCE_MIN_RECLAIMABLE_MIB * 1024 ** 2
        if reclaimable < minimum_reclaimable:
            return selected
        from dataclasses import replace
        potential_primary = replace(
            primary,
            free_bytes=min(
                int(snapshot['total_bytes']),
                int(snapshot['free_bytes']) + reclaimable,
            ),
        )
        potential = self._runtime(
            primary.index,
            secondary.index,
            {primary.index: potential_primary, secondary.index: secondary},
            admission.host,
        ).prepare(tokens, **requirements)
        if not potential.enabled:
            return selected
        potential_plan = potential.attention
        potential_bottleneck = max(
            int(potential_plan.primary_units), int(potential_plan.secondary_units)
        )
        head_gain = current_bottleneck - potential_bottleneck
        if head_gain < WDDM_REBALANCE_MIN_HEAD_GAIN:
            return selected
        attempted.add(key)
        target = int(potential_plan.primary_required_bytes + potential_plan.primary_reserve_bytes)
        result = request_cuda_headroom(
            device,
            options,
            reason='wddm-dual-balance-cache',
            snapshot=snapshot,
            required_free_bytes=target,
            minimum_reclaimable_mib=WDDM_REBALANCE_MIN_RECLAIMABLE_MIB,
            demand_bypass_cooldown=True,
            honor_cooldown=True,
            allow_vbar_release=False,
        )
        if not result.get('performed'):
            return selected
        refreshed = self._select_admission(primary.index, tokens, hidden, **requirements)
        refreshed_admission = refreshed[1]
        if refreshed_admission is None or not refreshed_admission.enabled:
            return selected
        refreshed_plan = refreshed_admission.attention
        refreshed_bottleneck = max(
            int(refreshed_plan.primary_units), int(refreshed_plan.secondary_units)
        )
        if refreshed_bottleneck >= current_bottleneck:
            return selected
        return refreshed

    def _coordinated_admission(self, primary, tokens, hidden, options, **requirements):
        selected = self._select_admission(primary, tokens, hidden, **requirements)
        runtime, admission, _reason = selected
        if admission is not None and admission.enabled:
            selected = self._rebalance_admitted_exact_cache(
                selected, options, tokens, hidden, requirements
            )
            admission = selected[1]
            backoff = self._cache_recovery_backoff()
            if backoff:
                backoff.pop(self._cache_recovery_key(admission, tokens, requirements), None)
            return selected
        if runtime is None or not self._recover_primary_admission_cache(admission, options, tokens, requirements):
            return selected
        selected = self._select_admission(primary, tokens, hidden, **requirements)
        key = 'readmitted' if selected[1] is not None and selected[1].enabled else 'still_rejected'
        if key == 'readmitted':
            backoff = self._cache_recovery_backoff()
            for recovered in (admission, selected[1]):
                backoff.pop(self._cache_recovery_key(recovered, tokens, requirements), None)
        return selected

    def _ensure_pool(self, admission, hidden, head_dim, rope=None, *, sol_route=False, total_heads=56, query_chunk=None):
        query_chunk = self.query_chunk if query_chunk is None else query_chunk
        if _pool_matches_admission(self._pool, admission, hidden, head_dim, query_chunk, rope, sol_route=sol_route, total_heads=total_heads):
            return False
        required = max(_prepared_weight_bytes(int(total_heads) if sol_route else admission.attention.secondary_units, hidden, head_dim), _rope_chunk_bytes(rope, admission.staging.input_chunk_tokens))
        self._pool = None
        self._pool = _PinnedPool(admission.staging.input_chunk_tokens, query_chunk, hidden, required,
                                 getattr(admission.staging, 'attention_slots', 1))
        return True

    def release_host_pool(self):
        """Release idle pinned staging RAM without invalidating this state."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            self._pool = None
            return True
        finally:
            self._lock.release()

    def _prepare_readout(self, attention, weight, ranges, secondary, pool, options, video_rows):
        from . import dual_projection
        heads, width = int(attention.heads), int(attention.head_dim)
        if isinstance(weight, fp8_output.Readout):
            left = weight.heads(heads, width, ranges[0][1])
            return left, fp8_output.HeadRows(secondary, (heads-ranges[0][1])*width)
        out0 = out_head_columns(weight, *ranges[0], heads, width)
        source1 = out_head_columns(weight, *ranges[1], heads, width)
        scale = fp8_output.checkpoint_scale(attention.out_proj, options, video_rows=video_rows)
        from ..quantization import fp8_relay
        local=fp8_relay.plan(weight,scale,*ranges[1],width,options,video_rows)
        left = fp8_output.head_scale(scale, *ranges[0], width, owner=weight)
        right = fp8_output.head_scale(scale, *ranges[1], width)
        if isinstance(right, fp8_output.W6Readout) and dual_projection.allowed(options, left, right):
            from . import dual_staging
            buffers = dual_staging.slots(pool, source1, options)
            if buffers is not None:
                out1 = torch.empty_like(source1, device=secondary)
                dual_staging.stage_direct(source1, out1, buffers)
                del source1
                def prepare_secondary(weight, scale):
                    with torch.cuda.device(weight.device):
                        return fp8_output.prepare(weight, scale)
                future = self._executor.submit(_inference_worker, prepare_secondary, out1, right)
                try:
                    out0 = fp8_output.prepare(out0, left)
                finally:
                    out1 = future.result()
                return out0, out1
        if dual_projection.allowed(options, left, right):
            from ..quantization import fp8_peer
            return fp8_peer.send(source1,pool,left,right,out0,
                lambda t: self._executor.submit(_inference_worker, dual_projection.receive, secondary, t),local)
        out1 = _stage_tensor(source1, secondary, pool, options=options)
        del source1
        return fp8_output.prepare(out0, left), fp8_output.prepare(out1, right)

    def _prepare_weights(self, attention, transformer_options, primary, secondary, primary_heads, pool, *, video_rows=0, plan=None):
        from ..quantization.h3_mixed_precision import _projection_weight_context
        import comfy.model_management as model_management
        heads = int(attention.heads)
        head_dim = int(attention.head_dim)
        ranges = ((0, primary_heads), (primary_heads, heads))
        with _projection_weight_context(attention.qkv_proj, primary, torch.float16, transformer_options) as prepared:
            weight, bias = prepared
            if bias is not None:
                raise RuntimeError('dual H3 attention requires bias-free QKV')
            qkv0 = qkv_head_rows(weight, *ranges[0], heads, head_dim)
            qkv1 = _peer_qkv(attention,weight,primary_heads,secondary,pool,transformer_options,plan)
        del prepared, weight, bias
        with _projection_weight_context(attention.out_proj, primary, torch.float32, transformer_options) as prepared:
            weight, bias = prepared
            if bias is not None:
                raise RuntimeError('dual H3 attention requires bias-free output projection')
            out0, out1 = self._prepare_readout(attention, weight, ranges, secondary, pool,
                                               transformer_options, video_rows)
        del prepared, weight, bias
        q_weight0 = model_management.cast_to(attention.q_norm.weight, dtype=torch.float32, device=primary).contiguous()
        k_weight0 = model_management.cast_to(attention.k_norm.weight, dtype=torch.float32, device=primary).contiguous()
        q_weight1 = _stage_tensor(q_weight0, secondary, pool)
        k_weight1 = _stage_tensor(k_weight0, secondary, pool)
        return ((qkv0, qkv1), (out0, out1), ((q_weight0, k_weight0), (q_weight1, k_weight1)))

    def _prepare_sol_qkv_and_output(self, attention, target, rope_freqs, transformer_options, primary, secondary, primary_heads, key_chunk, pool, *, video_rows=0, plan=None):
        """Replicate full-width QKV projection and retain one local head shard.

        Sol routing is sensitive to the full-width GEMM shape.  Projecting the
        same token chunk on both V100s keeps that shape and lets each device
        retain only its assigned heads.  This deliberately duplicates QKV
        compute to avoid sending three full-sequence Q/K/V head complements
        through host RAM after every chunk.
        """
        from ..quantization.h3_mixed_precision import _projection_weight_context
        import comfy.model_management as model_management
        heads = int(attention.heads)
        head_dim = int(attention.head_dim)
        ranges = ((0, primary_heads), (primary_heads, heads))
        with _projection_weight_context(attention.out_proj, primary, torch.float32, transformer_options) as prepared:
            weight, bias = prepared
            if bias is not None:
                raise RuntimeError('dual H3 attention requires bias-free output projection')
            out0, out1 = self._prepare_readout(attention, weight, ranges, secondary, pool,
                                               transformer_options, video_rows)
        del prepared, weight, bias
        q_weight = model_management.cast_to(attention.q_norm.weight, dtype=torch.float32, device=primary).contiguous()
        k_weight = model_management.cast_to(attention.k_norm.weight, dtype=torch.float32, device=primary).contiguous()
        q_weight1 = _stage_tensor(q_weight, secondary, pool)
        k_weight1 = _stage_tensor(k_weight, secondary, pool)
        rope1 = None if rope_freqs is None else _stage_rope(rope_freqs, secondary, pool,transformer_options)
        with ExitStack() as weight_owner:
            prepared = None
            if self.weight_profile in (INT8_CONVROT_PROFILE, W6A8_PROFILE):
                prepared = weight_owner.enter_context(_projection_weight_context(attention.qkv_proj, primary, torch.float16, transformer_options))
            tokens = int(target.shape[0])
            secondary_heads = heads - int(primary_heads)
            primary_qkv = tuple((torch.empty((1, primary_heads, tokens, head_dim), dtype=torch.float16, device=primary) for _ in range(3)))
            secondary_qkv = tuple((torch.empty((1, secondary_heads, tokens, head_dim), dtype=torch.float16, device=secondary) for _ in range(3)))
            secondary_input = torch.empty((min(tokens, key_chunk), int(target.shape[1])), dtype=torch.float16, device=secondary)
            if prepared is None:
                prepared = weight_owner.enter_context(_projection_weight_context(attention.qkv_proj, primary, torch.float16, transformer_options))
            qkv_weight, bias = prepared
            if bias is not None:
                raise RuntimeError('dual H3 attention requires bias-free QKV')
            qkv_weight1 = _peer_qkv(attention,qkv_weight,0,secondary,pool,transformer_options,plan)
            from ..attention import qkv_pipeline
            piped=qkv_pipeline.direct(self,attention,target,(qkv_weight,qkv_weight1),
                ((q_weight,k_weight),(q_weight1,k_weight1)),(rope_freqs,rope1),primary_heads,
                key_chunk,pool,transformer_options,plan,(primary_qkv,secondary_qkv))
            if piped is not None:return (piped,(out0,out1))
            for start in range(0, tokens, key_chunk):
                stop = min(tokens, start + key_chunk)
                count = stop - start
                scaled = target[start:stop] if target.dtype == torch.float16 else target[start:stop].mul(1.0 / 16.0).half()
                input1 = secondary_input[:count]
                _copy_via_host(scaled, input1, pool.input[:count])
                future1 = self._executor.submit(
                    _inference_worker, _local_qkv_chunk, attention, input1, qkv_weight1, q_weight1, k_weight1,
                    None if rope1 is None else rope1[:, start:stop], heads, already_scaled=True,
                    destinations=secondary_qkv, start=start, first_head=primary_heads)
                chunk0 = chunk1 = None
                try:
                    chunk0 = _local_qkv_chunk(
                        attention, scaled, qkv_weight, q_weight, k_weight,
                        None if rope_freqs is None else rope_freqs[:, start:stop], heads,
                        already_scaled=True, destinations=primary_qkv, start=start)
                    chunk1 = future1.result()
                except BaseException:
                    try:
                        future1.result()
                    except Exception:
                        pass
                    raise
                for index, tensor in enumerate(chunk0 or ()):
                    primary_qkv[index][:, :, start:stop].copy_(tensor[:, :primary_heads])
                for index, tensor in enumerate(chunk1 or ()):
                    secondary_qkv[index][:, :, start:stop].copy_(tensor[:, primary_heads:])
                del chunk0, chunk1, input1, scaled, future1
        return ((primary_qkv, secondary_qkv), (out0, out1))

    def run(self, attention, target, rope_freqs, transformer_options, fallback, *, sol_config=None, input_plan=None):
        dual_mode = 'sol_sparse' if isinstance(sol_config, dict) else 'exact'
        if self.active_residual_checkpoint is not None:
            original_fallback = fallback
            qkv_bytes = 3 * len(target) * int(attention.heads) * int(attention.head_dim) * 2
            def fallback(x, *args, **kwargs):
                # Never attempt a known-impossible full Q/K/V allocation in
                # the live allocation graph. The caller restores the root.
                free, total = torch.cuda.mem_get_info(x.device)
                if free < qkv_bytes + max(256 << 20, int(total*.06)):
                    raise torch.cuda.OutOfMemoryError('H3 dual checkpoint: unsafe single-device QKV fallback')
                return original_fallback(x, *args, **kwargs)
        primary_index = int(target.device.index)
        signature = (primary_index, int(target.shape[0]), int(target.shape[1]))
        from ..quantization.h3_mixed_precision import AUDIO_RANGES_OPTION_KEY
        audio_ranges = tuple(transformer_options.get(AUDIO_RANGES_OPTION_KEY, ()))
        audio_rows = sum((max(0, int(stop) - int(start)) for start, stop in audio_ranges))
        key_chunk = max(1, int(transformer_options.get('v100_h3_qkv_chunk_tokens', 1024)))
        requirements = dict(query_chunk=self.query_chunk, active_phases=('attention',), sol_route=dual_mode == 'sol_sparse', audio_rows=audio_rows, audio_key_chunk=key_chunk, host_attention_slots=2 if self.range_pipeline_enabled else 1, attention_minimum_heads=8 if dual_mode == 'sol_sparse' else 19)
        requirements.update(self._range_cost_requirements(
            primary_index,int(target.shape[0]),int(target.shape[1]),transformer_options,sol_config,
            total=int(attention.heads),minimum=requirements['attention_minimum_heads']))
        scope_key=self._sol_scope_key(primary_index,target.shape[0],target.shape[1],sol_config)
        if scope_key in self._sol_head_scopes:requirements['attention_primary_heads']=self._sol_head_scopes[scope_key]
        if self.active_residual_checkpoint is not None:
            requirements['attention_residual_backup_bytes'] = self.active_residual_checkpoint.nbytes
            if not self.active_residual_checkpoint.pinned:
                requirements['attention_pageable_backup'] = True
        hidden = int(target.shape[1])
        head_dim = int(attention.head_dim)
        if not self._lock.acquire(blocking=False):
            return fallback(dual_io.original(input_plan, target), rope_freqs=rope_freqs, transformer_options=transformer_options)
        runtime = admission = None
        selected = None
        rejection_reason = None
        from ..memory.graph_capacity import active_primary_graph, acquire as acquire_graph_workspace
        graph_context = None
        acquired_qkv = None
        try:
            graph_context = active_primary_graph(target.device)
            if graph_context is None:
                from ..quantization import fp8_shards
                fp8_shards.guard()
            if self.weight_profile in (INT8_CONVROT_PROFILE, W6A8_PROFILE):
                requirements['attention_decode_extra_bytes'] = dual_attention_decode_extra_bytes(self.weight_profile, heads=int(attention.heads), head_dim=int(attention.head_dim), hidden=int(target.shape[1]))
            checkpoint=self.active_residual_checkpoint
            preacquired=None if checkpoint is None else checkpoint.take_workspace()
            selected = None if graph_context is not None else self._validated_balanced_lease(
                primary_index, int(target.shape[0]), hidden, head_dim,
                rope_freqs, int(attention.heads), requirements,
            )
            if preacquired is not None:
                selected,acquired_qkv,requirements=preacquired
            elif graph_context is not None:
                selected, acquired_qkv, requirements = acquire_graph_workspace(
                    self, primary_index, int(target.shape[0]), hidden, head_dim,
                    transformer_options, requirements,
                )
            elif selected is None:
                selected = self._coordinated_admission(
                    primary_index, int(target.shape[0]), hidden,
                    transformer_options, **requirements,
                )
            runtime, admission, rejection_reason = selected
        except Exception as error:
            if not isinstance(error, _ProbeUnavailable) and (not _recoverable_probe_failure(error)):
                raise
            rejection_reason = 'device-probe-unavailable'
        finally:
            if runtime is None:
                self._lock.release()
        if runtime is None:
            return fallback(dual_io.original(input_plan, target), rope_freqs=rope_freqs, transformer_options=transformer_options)
        secondary_index = runtime.secondary_index
        failure_key = self._failure_key(primary_index, secondary_index, target.shape[0], target.shape[1], dual_mode == 'sol_sparse')
        transaction = OperationTransaction(f'dual-{dual_mode}-attention')
        transaction.start()
        failure = None
        receipt = None
        on_recovery = None
        admission_rejected = False
        qkv_futures = None
        audio_futures = None
        secondary_future = None
        primary_batch = secondary_batch = None
        primary_part = None
        cuda_started = False
        graph_owned = False
        propagating_error = False
        primary = torch.device('cuda', primary_index)
        secondary = torch.device('cuda', secondary_index)
        values = {'weights': None, 'out_weights': None, 'norms': None, 'x1': None, 'rope1': None, 'qkv': None, 'audio': None, 'returned': None, 'sol_streams': None, 'sol_iterators': None, 'pending': []}
        values['primary_qkv'] = acquired_qkv
        acquired_qkv = None
        try:
            if preacquired is not None:
                # Norm1 has run since the workspace was acquired. Its scratch
                # can grow the allocation graph enough to consume the reserve.
                from ..memory.runtime_memory import request_cuda_headroom
                held = sum(t.numel() * t.element_size() for t in values['primary_qkv'])
                budget = admission.attention
                remaining = budget.primary_required_bytes + budget.primary_reserve_bytes - held
                if torch.cuda.mem_get_info(primary)[0] < remaining:
                    request_cuda_headroom(primary, transformer_options,
                        reason='residual-post-norm1', required_free_bytes=remaining,
                        minimum_reclaimable_mib=0, allow_vbar_release=True)
                admission = runtime.prepare(len(target), **requirements)
            for _attempt in range(4):
                if not admission.enabled and graph_context is not None:
                    from ..memory.graph_capacity import smaller_windows
                    admission, requirements = smaller_windows(runtime, len(target), requirements, admission)
                query_chunk = requirements['query_chunk']
                if (not admission.enabled and admission.reason == 'insufficient-host-staging'
                        and preacquired is not None and checkpoint.pinned and not checkpoint.cursor):
                    # A late fall in commit headroom can invalidate the plan
                    # after Norm1. Do not double-credit the old buffer during
                    # migration, even when the host allocator caches it.
                    live = system_host_memory()
                    if live.limits()[1] < checkpoint.nbytes + (384 << 20):
                        break
                    checkpoint.demote()
                    requirements['attention_pageable_backup'] = True
                    admission = runtime.prepare(len(target), **requirements)
                if not admission.enabled or _pool_matches_admission(self._pool, admission, hidden, head_dim, query_chunk, rope_freqs, sol_route=dual_mode == 'sol_sparse', total_heads=int(attention.heads)):
                    break
                self._ensure_pool(admission, hidden, head_dim, rope_freqs, sol_route=dual_mode == 'sol_sparse', total_heads=int(attention.heads), query_chunk=query_chunk)
                admission = runtime.prepare(int(target.shape[0]), **requirements)
            if not admission.enabled or not _pool_matches_admission(self._pool, admission, hidden, head_dim, query_chunk, rope_freqs, sol_route=dual_mode == 'sol_sparse', total_heads=int(attention.heads)):
                raise _DualAdmissionFallback
            primary_heads = int(admission.attention.primary_units)
            secondary_heads = int(admission.attention.secondary_units)
            tokens = int(target.shape[0])
            if scope_key is not None:self._sol_head_scopes.setdefault(scope_key,primary_heads)
            pool = self._pool
            cuda_started = True
            values['returned'] = torch.empty((query_chunk, int(target.shape[1])), dtype=torch.float32, device=primary)
            # Admission has finished. Never pack a live root residual.
            if input_plan is not None:
                values['packed'] = input_plan.prepare(target, values['returned'], transaction)
            if graph_context is not None:
                from ..attention.graph_attention import run as run_graph_owned
                graph_owned = True
                run_graph_owned(
                    self, attention, target, rope_freqs, transformer_options,
                    primary, secondary, primary_heads, secondary_heads,
                    key_chunk, pool, audio_ranges, values, transaction,
                    sol_config=sol_config, plan=admission.attention, query_chunk=query_chunk,
                    audio_query_chunk=requirements.get('audio_query_chunk',512),
                )
                transaction.commit()
                self.last_head_splits[(primary_index,tuple(target.shape))]=(primary_heads,secondary_heads)
                return target
            packed = values.get('packed')
            qkv_source = target if packed is None else packed
            if dual_mode == 'sol_sparse':
                values['qkv'], values['out_weights'] = self._prepare_sol_qkv_and_output(attention, qkv_source, rope_freqs, transformer_options, primary, secondary, primary_heads, key_chunk, pool, video_rows=tokens-audio_rows, plan=admission.attention)
            else:
                values['weights'], values['out_weights'], values['norms'] = self._prepare_weights(attention, transformer_options, primary, secondary, primary_heads, pool, video_rows=tokens-audio_rows, plan=admission.attention)
                from ..attention import qkv_pipeline
                if rope_freqs is not None:
                    values['rope1'] = _stage_rope(rope_freqs, secondary, pool,transformer_options)
                values['qkv']=qkv_pipeline.direct(self,attention,packed,values['weights'],values['norms'],
                    (rope_freqs,values['rope1']),primary_heads,key_chunk,pool,transformer_options,admission.attention)
                if values['qkv'] is None:
                    values['x1'] = _stage_scaled_input(qkv_source, secondary, pool, transformer_options)
                    qkv_futures = (self._executor.submit(_inference_worker, _local_qkv, attention, qkv_source, values['weights'][0], *values['norms'][0], rope_freqs, primary_heads, key_chunk, already_scaled=packed is not None), self._executor.submit(_inference_worker, _local_qkv, attention, values['x1'], values['weights'][1], *values['norms'][1], values['rope1'], secondary_heads, key_chunk, already_scaled=True))
                    values['pending'] = list(qkv_futures)
                    values['qkv'] = tuple(future.result() for future in qkv_futures)
                    values['pending'].clear()
                    qkv_futures = None
                _release_exact_qkv_inputs(values)
            audio_futures = (self._executor.submit(_inference_worker, _local_audio, values['qkv'][0], audio_ranges, primary_heads, int(attention.head_dim), key_chunk), self._executor.submit(_inference_worker, _local_audio, values['qkv'][1], audio_ranges, secondary_heads, int(attention.head_dim), key_chunk))
            values['pending'] = list(audio_futures)
            values['audio'] = tuple(future.result() for future in audio_futures)
            values['pending'].clear()
            audio_futures = None
            scale = int(attention.head_dim) ** (-0.5)
            if dual_mode == 'sol_sparse':
                effective_config = dict(sol_config)
                effective_config['scale'] = scale
                configs=self.sol_stream_configs(effective_config,primary,secondary,primary_heads,secondary_heads)
                stream_futures = (self._executor.submit(_inference_worker, _local_sol_stream, values['qkv'][0], configs[0]), self._executor.submit(_inference_worker, _local_sol_stream, values['qkv'][1], configs[1]))
                values['pending'] = list(stream_futures)
                stream_results = tuple((future.result() for future in stream_futures))
                values['pending'].clear()
                values['sol_streams'] = tuple((result[0] for result in stream_results))
                values['sol_iterators'] = tuple((iter(stream) for stream in values['sol_streams']))
                from .dual_range_pipeline import run_ranges,stage_secondary
                timing=self.range_timing(primary,transformer_options)
                secondary_metrics={}
                def next_secondary(slot):
                    torch.cuda.set_device(secondary)
                    if timing is not None:
                        begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);begin.record()
                    start,part=_local_sol_next(values['sol_iterators'][1],values['out_weights'][1],values['audio'][1])
                    if timing is not None:end.record()
                    count=int(part.shape[0])
                    copy_ms=stage_secondary(part,pool,slot,secondary,profile=timing is not None,
                                            layout=fp8_output.joint(values['out_weights'][1]))
                    if timing is not None:secondary_metrics.update(compute_ms=float(begin.elapsed_time(end)),transfer_ms=copy_ms)
                    return start,count
                report=run_ranges(tokens=tokens,primary=primary,pool=pool,returned=values['returned'],target=target,
                    layout=fp8_output.joint(values['out_weights'][0],values['audio'][0]),
                    transaction=transaction,next_primary=lambda:_local_sol_next(values['sol_iterators'][0],values['out_weights'][0],values['audio'][0]),
                    next_secondary=next_secondary,submit=lambda function,*args:self._executor.submit(_inference_worker,function,*args),
                    pipeline=self.range_pipeline_enabled,timing=timing,secondary_timing=lambda:secondary_metrics,residual_sink=self.active_residual_checkpoint)
            else:
                from ..native.sol_native import load_sol_ops
                from .dual_range_pipeline import run_ranges,stage_secondary
                ops=load_sol_ops(require_dense=True)
                audio_skip_ranges=_exact_audio_skip_ranges(values['audio'][0],tokens)
                timing=self.range_timing(primary,transformer_options)
                secondary_metrics={};primary_cursor=[0];secondary_cursor=[0]
                largest_shard = max(primary_heads, secondary_heads)
                primary_batch = ExactVideoBatch.for_primary(largest_shard, transformer_options, primary)
                secondary_batch = ExactVideoBatch(largest_shard, transformer_options)
                def next_primary():
                    start=primary_cursor[0];stop=min(tokens,start+self.query_chunk);primary_cursor[0]=stop
                    return start,_local_range(ops,values['qkv'][0],values['out_weights'][0],start,stop,tokens,scale,values['audio'][0],audio_skip_ranges=audio_skip_ranges,video_batch=primary_batch)
                def next_secondary(slot):
                    torch.cuda.set_device(secondary)
                    start=secondary_cursor[0];stop=min(tokens,start+self.query_chunk);secondary_cursor[0]=stop
                    if timing is not None:
                        begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);begin.record()
                    part=_local_range(ops,values['qkv'][1],values['out_weights'][1],start,stop,tokens,scale,values['audio'][1],audio_skip_ranges=audio_skip_ranges,video_batch=secondary_batch)
                    if timing is not None:end.record()
                    copy_ms=stage_secondary(part,pool,slot,secondary,profile=timing is not None,
                                            layout=fp8_output.joint(values['out_weights'][1]))
                    if timing is not None:secondary_metrics.update(compute_ms=float(begin.elapsed_time(end)),transfer_ms=copy_ms)
                    return (start,stop-start,True) if part.dtype == torch.float16 else (start,stop-start)
                report=run_ranges(tokens=tokens,primary=primary,pool=pool,returned=values['returned'],target=target,
                    layout=fp8_output.joint(values['out_weights'][0],values['audio'][0]),
                    transaction=transaction,next_primary=next_primary,next_secondary=next_secondary,
                    submit=lambda function,*args:self._executor.submit(_inference_worker,function,*args),pipeline=self.range_pipeline_enabled,
                    timing=timing,secondary_timing=lambda:secondary_metrics,residual_sink=self.active_residual_checkpoint,
                    overlap_return=primary_batch.overlap_return(primary_heads, self.query_chunk))
            self.record_range_timing(report,tokens,(primary_heads,secondary_heads),transformer_options,sol_config=sol_config,devices=(primary_index,secondary_index))
            transaction.commit()
            self.last_head_splits[(primary_index,tuple(target.shape))]=(primary_heads,secondary_heads)
            try:
                self._remember_balanced_lease(
                    (runtime, admission, rejection_reason),
                    primary_index, tokens, hidden, requirements,
                )
            except Exception:
                pass
            return target
        except _DualAdmissionFallback:
            admission_rejected = True
            retry_checkpoint = (getattr(self._transient_local, 'can_retry_checkpoint', False)
                and dual_mode == 'exact' and graph_context is not None
                and not admission.enabled and admission.reason == 'graph-workspace-unavailable'
                and self.active_residual_checkpoint is None)
            if not retry_checkpoint:
                self._warn_admission_fallback(int(target.shape[0]), dual_mode,
                    admission.reason if not admission.enabled else 'host-pool-unavailable')
            self._drop_balanced_lease(
                primary_index, int(target.shape[0]), hidden, requirements
            )
            transaction.abort()
        except Exception as error:
            failure = (type(error).__name__, 'dual attention execution failed')
            receipt = transaction.abort()
            self._drop_balanced_lease(
                primary_index, int(target.shape[0]), hidden, requirements
            )
            fatal = _fatal_device_failure(error)
            LOGGER.warning(
                'H3 dual attention %s: mode=%s tokens=%d error=%s.',
                'aborted' if fatal else 'quarantined for single-device retry',
                dual_mode, int(target.shape[0]), type(error).__name__,
            )
            if fatal:
                propagating_error = True
                raise
            on_recovery = self._quarantine(failure_key, error, preflight=not cuda_started)
        except BaseException:
            propagating_error = True
            raise
        finally:
            cleanup_failure = None

            def record_cleanup_failure(error):
                nonlocal cleanup_failure
                if cleanup_failure is None and _fatal_device_failure(error):
                    # Keep the diagnostic, not a traceback retaining CUDA locals.
                    cleanup_failure = RuntimeError(str(error))

            try:
                for future in values.get('pending') or ():
                    try:
                        future.result()
                    except Exception as error:
                        record_cleanup_failure(error)
                for stream in values.get('sol_streams') or ():
                    try:
                        stream.close()
                    except Exception as error:
                        record_cleanup_failure(error)
                qkv_futures = audio_futures = secondary_future = None
                primary_part = None
                if primary_batch is not None:
                    primary_batch.rows = secondary_batch.rows = None
                workspace = getattr(values.get('primary_qkv'), 'secondary', None)
                if workspace is not None:
                    from ..memory.graph_workspace import release_secondary
                    try:
                        release_secondary(self, workspace)
                    except Exception as error:
                        record_cleanup_failure(error)
                        LOGGER.warning('H3 secondary QKV cleanup failed (%s).', type(error).__name__)
                for key in tuple(values):
                    values[key] = None
                if cuda_started:
                    try:
                        torch.cuda.synchronize(primary)
                    except Exception as error:
                        record_cleanup_failure(error)
                    if not graph_owned:
                        try:
                            torch.cuda.synchronize(secondary)
                        except Exception as error:
                            record_cleanup_failure(error)
            finally:
                self._lock.release()
            if cleanup_failure is not None and not propagating_error:
                raise cleanup_failure from None
        if admission_rejected:
            if retry_checkpoint:
                raise _RetryWithResidualCheckpoint()
            return fallback(dual_io.original(input_plan, target), rope_freqs=rope_freqs, transformer_options=transformer_options)
        from ..quantization import fp8_shards
        fp8_shards.release()
        for device in (primary, secondary):
            try:
                if graph_owned and device == secondary:
                    from ..attention.graph_attention import release_cached_secondary
                    self._graph_executor.submit(_inference_worker, release_cached_secondary, secondary).result()
                    continue
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
            except Exception:
                pass
        raise DualAttentionRetry(*failure, partial_target_write=receipt['fresh_target_required'], fallback=fallback, devices=(primary_index, secondary_index), on_recovery=on_recovery) from None

def make_retrying_block_core(single_attention):
    """Recreate disposable norm1 input before a transactional fallback."""
    from ..quantization import fp8_residual

    def prepare(block, x, shift, scale, segments, options):
        from comfy.ldm.minimax.model import _mod_scale_shift
        h = block.norm1(x)
        state = options.get(OPTION_KEY) if isinstance(options, dict) else None
        plan = dual_io.plan(block, state, x, h, shift, scale, segments, options)
        if plan is None:
            h = _mod_scale_shift(h, shift, scale, segments)
        return h, plan

    def ordinary(self, x, t_emb, mod_segments, rope_freqs, transformer_options={},prepared_shifts=None,prepared_norm1=None):
        # Only the full-width fallback calls the single QKV allocator. Keep
        # its temporary-value receipt scoped through this block's MLP, never
        # across a checkpoint retry, another layer, or the worker thread.
        if (x.is_cuda and x.ndim == 2 and len(x) >= 65536
                and weight_profile_from_options(transformer_options) == FP8_E4M3_PROFILE
                and fp8_output.UPCOMING_PAIR.get() is None):
            receipt = {'ordinary_dual': True}
            token = fp8_output.UPCOMING_PAIR.set((transformer_options, x.device, self.mlp, receipt))
            try:
                return run_ordinary(self, x, t_emb, mod_segments, rope_freqs, transformer_options,
                                    prepared_shifts, prepared_norm1)
            finally:
                fp8_output.UPCOMING_PAIR.reset(token)
        return run_ordinary(self, x, t_emb, mod_segments, rope_freqs, transformer_options,
                            prepared_shifts, prepared_norm1)

    def run_ordinary(self, x, t_emb, mod_segments, rope_freqs, transformer_options,
                     prepared_shifts, prepared_norm1):
        from comfy.ldm.minimax.model import _mod_gate, _mod_scale_shift
        shifts = self.adaln_proj(t_emb) if prepared_shifts is None else prepared_shifts
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = shifts
        h, plan = prepare(self, x, shift_msa, scale_msa, mod_segments, transformer_options) if prepared_norm1 is None else prepared_norm1.pop()
        retry_info = None
        try:
            attention_out = self.attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options,
                                      **({'_input_plan': plan} if plan is not None else {}))
        except DualAttentionRetry as retry:
            retry_info = (retry.fallback, retry.devices, retry.on_recovery)
            retry.__traceback__ = None
        if retry_info is not None:
            fallback, devices, on_recovery = retry_info
            del h
            for device_index in devices:
                try:
                    with torch.cuda.device(device_index):
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
            attention_out = fallback(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
        x = _mod_gate(x, gate_msa, attention_out, mod_segments)
        del h, attention_out
        result = fp8_residual.finish(self, x, shift_mlp, scale_mlp, gate_mlp, mod_segments, transformer_options)
        if retry_info is not None and on_recovery is not None:
            on_recovery()
        return result
    def forward(self,x,t_emb,mod_segments,rope_freqs,transformer_options={}):
        state=transformer_options.get(OPTION_KEY) if isinstance(transformer_options,dict) else None
        from .dual_residual_checkpoint import eligible_root
        checkpoint_candidate=isinstance(state,DualExactAttentionState) and state.residual_checkpoint_enabled and state._root_residual_owned and eligible_root(x)
        if checkpoint_candidate and state.weight_profile in WINDOWED_VIDEO_PROFILES:
            # A full FP32 norm1 and balanced local FP16 QKV each cost one
            # residual. Above 60% physical capacity for these three buffers,
            # reserve QKV before norm1 grows the block allocation graph.
            shape_key = (int(x.device.index), tuple(x.shape))
            if shape_key not in state.checkpoint_shapes:
                free, total = torch.cuda.mem_get_info(x.device)
                size = x.numel() * x.element_size()
                if 5 * size > total and free < 2 * size + total // 10:
                    state.checkpoint_shapes.add(shape_key)
        forced_checkpoint=isinstance(state,DualExactAttentionState) and state.should_checkpoint_root(x)
        if not checkpoint_candidate and not forced_checkpoint:
            return ordinary(self,x,t_emb,mod_segments,rope_freqs,transformer_options)
        from comfy.ldm.minimax.model import _mod_gate,_mod_scale_shift
        shifts=self.adaln_proj(t_emb)
        shift_msa,scale_msa,gate_msa,shift_mlp,scale_mlp,gate_mlp=shifts
        if not forced_checkpoint:
            norm_failure=None
            try:h=prepare(self,x,shift_msa,scale_msa,mod_segments,transformer_options)
            except Exception as error:
                if _fatal_device_failure(error) or not _resource_failure(error):raise
                norm_failure=str(error);error.__traceback__=None
            if norm_failure is None:
                norm_owner=[h];del h
                local = state._transient_local
                previous = getattr(local, 'can_retry_checkpoint', False)
                local.can_retry_checkpoint = (state.weight_profile in WINDOWED_VIDEO_PROFILES
                    and (int(x.device.index), tuple(x.shape)) not in state.checkpoint_failed_shapes)
                try:
                    return ordinary(self,x,t_emb,mod_segments,rope_freqs,transformer_options,prepared_shifts=shifts,prepared_norm1=norm_owner)
                except _RetryWithResidualCheckpoint as error:
                    error.__traceback__ = None
                    norm_failure = 'dual QKV workspace unavailable after norm1'
                finally:
                    local.can_retry_checkpoint = previous
            state.checkpoint_shapes.add((int(x.device.index),tuple(x.shape)))
        checkpoint=state.try_residual_checkpoint(x,gate_msa,mod_segments,transformer_options)
        if checkpoint is None:
            if forced_checkpoint and state.weight_profile in WINDOWED_VIDEO_PROFILES:
                # A failed backup must not blindly allocate another FP32 root
                # and unbounded QKV while the allocation graph is live.
                free, total = torch.cuda.mem_get_info(x.device)
                if 5*x.nbytes > total and free < x.nbytes + max(256 << 20, int(total*.06)):
                    raise torch.cuda.OutOfMemoryError('H3 residual workspace unavailable, unsafe full norm1 retry')
            if not forced_checkpoint:raise torch.cuda.OutOfMemoryError('H3 norm1 checkpoint admission declined: '+norm_failure)
            return ordinary(self,x,t_emb,mod_segments,rope_freqs,transformer_options,prepared_shifts=shifts)
        state.active_residual_checkpoint=checkpoint
        retry_info=None
        use_ordinary=False
        try:
            try:
                checkpoint.normalize_inplace(self.norm1)
                _mod_scale_shift(x,shift_msa,scale_msa,mod_segments)
            except Exception as error:
                if _fatal_device_failure(error):raise
                if not _resource_failure(error):raise
                error.__traceback__=None
                checkpoint.restore()
                state.checkpoint_failed_shapes.add((int(x.device.index),tuple(x.shape)))
                use_ordinary=True
            if not use_ordinary:
                try:
                    attention_out=self.attn(x,rope_freqs=rope_freqs,transformer_options=transformer_options)
                except DualAttentionRetry as retry:
                    retry_info=(retry.fallback,retry.devices,retry.on_recovery)
                    retry.__traceback__=None
                if retry_info is not None:
                    checkpoint.restore()
                    checkpoint.normalize_inplace(self.norm1)
                    _mod_scale_shift(x,shift_msa,scale_msa,mod_segments)
                    attention_out=retry_info[0](x,rope_freqs=rope_freqs,transformer_options=transformer_options)
                if not checkpoint.complete:checkpoint.finish_full(attention_out)
                del attention_out
                result = fp8_residual.finish(self, x, shift_mlp, scale_mlp, gate_mlp, mod_segments, transformer_options)
                if retry_info is not None and retry_info[2] is not None:retry_info[2]()
                if checkpoint.complete:
                    ready = torch.cuda.Event()
                    ready.record(torch.cuda.current_stream(x.device))
                    state._transient_local.residual_slot = ((int(x.device.index),tuple(x.shape)),checkpoint.backup,ready)
                return result
        except Exception as error:
            if not _fatal_device_failure(error):checkpoint.restore()
            raise
        finally:
            state.active_residual_checkpoint=None
            checkpoint.close()
        return ordinary(self,x,t_emb,mod_segments,rope_freqs,transformer_options,prepared_shifts=shifts)

    setattr(forward, BLOCK_PATCH_MARKER, True)
    return forward

def make_dual_attention_forward(single_attention, state):

    def forward(self, x, rope_freqs=None, transformer_options={}, _input_plan=None):
        sol_state = None
        if not isinstance(transformer_options, dict):
            return single_attention(dual_io.original(_input_plan, x), rope_freqs=rope_freqs, transformer_options=transformer_options)
        bypass_reason = state._base_bypass_reason(x, transformer_options)
        if bypass_reason is not None:
            return single_attention(dual_io.original(_input_plan, x), rope_freqs=rope_freqs, transformer_options=transformer_options)
        from ..attention.sol_attention import MODE_SOL
        dual_mode = 'exact'
        sol_config = None
        if transformer_options.get(SELECTED_BACKEND_KEY) == MODE_SOL:
            from ..attention.fused_sol_speed import DUAL_ROUTE_EXACT, DUAL_ROUTE_SOL_SPARSE, STATE_KEY as SOL_STATE_KEY, _layer_tau_delta, dual_high_level_route
            from ..attention.sol_calibration import AUDIO_RANGES_KEY
            sol_state = transformer_options.get(SOL_STATE_KEY)
            owner, reason = dual_high_level_route(sol_state, transformer_options, int(x.shape[0]))
            if owner not in (DUAL_ROUTE_EXACT, DUAL_ROUTE_SOL_SPARSE):
                return single_attention(dual_io.original(_input_plan, x), rope_freqs=rope_freqs, transformer_options=transformer_options)
            if owner == DUAL_ROUTE_SOL_SPARSE:
                dual_mode = 'sol_sparse'
                block_index = int(transformer_options.get('v100_h3_block_index', 0))
                effective_tau = max(0.0, min(4.0, float(sol_state.tau) + _layer_tau_delta(transformer_options, block_index, int(x.shape[0]))))
                dual_audio_ranges = tuple(transformer_options.get(AUDIO_RANGES_KEY, ()))
                sol_config = {'tau': effective_tau, 'prefix_stop': int(transformer_options.get('v100_sol_attention_prefix_stop', 0)), 'memory_limit_mib': int(sol_state.memory_limit_mib), 'stream_chunk_tokens': int(state.query_chunk), 'audio_ranges': dual_audio_ranges, 'audio_overwrite_active': bool(dual_audio_ranges)}
                from ..attention.fused_sol_speed import _adaptive_budget_policy, has_future_sol_step
                policy=_adaptive_budget_policy(transformer_options,int(x.shape[0]))
                sol_config['adaptive_enabled']=bool(policy is not None and policy.get('dual_head_local',False))
                if sol_config['adaptive_enabled']:
                    sol_config['adaptive_future']=has_future_sol_step(sol_state, transformer_options)
                sol_config['route_context']={'step_index':int(sol_state.current_step),'block_index':block_index}
        result = state.run(self, x, rope_freqs, transformer_options, single_attention, sol_config=sol_config,
                           **({'input_plan': _input_plan} if _input_plan is not None else {}))
        return result
    forward._dual_io_state = state
    forward._dual_io_code = forward.__code__
    setattr(forward, PATCH_MARKER, True)
    return forward

def dual_exact_attention_outer_sample_wrapper(executor, *args, **kwargs):
    options = getattr(getattr(executor, 'class_obj', None), 'model_options', {}).get('transformer_options', {})
    state = options.get(OPTION_KEY)
    if not isinstance(state, DualExactAttentionState):
        return executor(*args, **kwargs)
    try:
        state.begin_sample()
        return executor(*args, **kwargs)
    finally:
        if state.adaptive_budget_controller is not None:state.adaptive_budget_controller.release_history()
        state._transient_local.residual_slot = None
        state.release_host_pool()

class _DualAttentionInstaller:
    """Compatibility implementation used internally by H3V100Optimize."""

    def patch(self, model, run_nonce=0, secondary_device='auto'):
        import comfy.patcher_extension
        from ..quantization.h3_mixed_precision import BLOCK_PATCH_MARKER as MAIN_BLOCK_MARKER, PATCH_MARKER as MAIN_ATTENTION_MARKER, _make_h3_block_forward
        from ..attention.sol_attention import MODE_FLASH, MODE_SOL
        from ..quantization.weight_profile import FP8_E4M3_PROFILE, WEIGHT_PROFILE_OPTION_KEY
        patched = model.clone()
        patched.model_options = dict(patched.model_options)
        options = dict(patched.model_options.get('transformer_options', {}))
        patched.model_options['transformer_options'] = options
        if options.get(SELECTED_BACKEND_KEY) not in (MODE_FLASH, MODE_SOL):
            raise RuntimeError('Dual Attention requires the main H3 V100 Optimize node with attention_backend=flash_attn or sol_attn.')
        if options.get(SELECTED_BACKEND_KEY) == MODE_SOL:
            from ..attention.fused_sol_speed import STATE_KEY as SOL_STATE_KEY
            from ..attention.sol_calibration import HardSparseSpeedState
            if not isinstance(options.get(SOL_STATE_KEY), HardSparseSpeedState):
                raise RuntimeError('Dual Attention requires the integrated Sol state when attention_backend=sol_attn.')
        adaptive_policy=options.get(ADAPTIVE_BUDGET_POLICY_KEY)
        adaptive_local=bool(options.get(SELECTED_BACKEND_KEY)==MODE_SOL and isinstance(adaptive_policy,dict) and adaptive_policy.get('enabled') and adaptive_policy.get('owner')=='main' and adaptive_policy.get('dual_head_local',False))
        if not adaptive_local:options.pop(ADAPTIVE_BUDGET_POLICY_KEY,None)
        if options.get(WEIGHT_PROFILE_OPTION_KEY) not in (FP8_E4M3_PROFILE, INT8_CONVROT_PROFILE, W6A8_PROFILE):
            raise RuntimeError('Dual Attention requires a validated FP8 E4M3, W6A8 or INT8-ConvRot H3 core.')
        if options.get('prefetch_dynamic_vbars', False):
            raise RuntimeError('Dual Exact Attention requires Dynamic VBAR prefetch to remain disabled.')
        if OPTION_KEY in options:
            raise RuntimeError('Only one dual exact-attention state may be active.')
        diffusion_model = patched.get_model_object('diffusion_model')
        blocks = getattr(diffusion_model, 'blocks', None)
        if not blocks:
            raise RuntimeError('Dual Exact Attention expected MiniMax H3 blocks.')
        profile = options[WEIGHT_PROFILE_OPTION_KEY]
        if profile in WINDOWED_VIDEO_PROFILES:
            from ..quantization.fp8_residual import install_final_windows
            install_final_windows(patched, diffusion_model)
        state = DualExactAttentionState(secondary_index=_parse_secondary_device(secondary_device),
            weight_profile=profile, performance_floor_tokens=_dual_performance_floor(
                profile, options=options, model_patches=getattr(model, 'patches', None)))
        from ..memory.residual_lifetime import MARKER as ROOT_MARKER
        from ..memory.h3_prefetch_guard import _unwrap_our_forward as unwrap_root_guard
        root_forward=patched.object_patches.get('diffusion_model._forward')
        if root_forward is not None:root_forward=unwrap_root_guard(root_forward)
        state._root_residual_owned=bool(getattr(getattr(root_forward,'__func__',root_forward),ROOT_MARKER,False))
        if adaptive_local:
            from .dual_sol_adaptive import DualAdaptiveBudgetController, TAG
            sol_state=options[SOL_STATE_KEY]
            state.adaptive_budget_controller=DualAdaptiveBudgetController(
                min_tokens=int(adaptive_policy['min_tokens']),minimum_gain=float(sol_state.minimum_gain),
                history_limit_mib=int(adaptive_policy['state'].history_limit_mib))
            adaptive_policy=dict(adaptive_policy)
            adaptive_policy['dual_controller']=state.adaptive_budget_controller
            adaptive_policy['tag']=str(adaptive_policy['tag'])+'|'+TAG
            options[ADAPTIVE_BUDGET_POLICY_KEY]=adaptive_policy
        options[OPTION_KEY] = state
        for index, block in enumerate(blocks):
            attention_key = f'diffusion_model.blocks.{index}.attn.forward'
            single_attention = patched.object_patches.get(attention_key)
            function = getattr(single_attention, '__func__', single_attention)
            if single_attention is None or not getattr(function, MAIN_ATTENTION_MARKER, False):
                raise RuntimeError(f'block {index} is missing the validated H3 V100 attention patch')
            block_key = f'diffusion_model.blocks.{index}.forward'
            main_block = patched.object_patches.get(block_key)
            block_function = getattr(main_block, '__func__', main_block)
            if main_block is None or not getattr(block_function, MAIN_BLOCK_MARKER, False):
                raise RuntimeError(f'block {index} is missing the validated H3 V100 block patch')
            core = types.MethodType(make_retrying_block_core(single_attention), block)
            wrapped = _make_h3_block_forward(core, index, len(blocks))
            setattr(wrapped, BLOCK_PATCH_MARKER, True)
            patched.add_object_patch(block_key, types.MethodType(wrapped, block))
            patched.add_object_patch(attention_key, types.MethodType(make_dual_attention_forward(single_attention, state), block.attn))
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, LIFECYCLE_WRAPPER_KEY, dual_exact_attention_outer_sample_wrapper)
        return (patched,)

def patch_model_for_dual_attention(model, *, secondary_device='auto'):
    """Install the integrated main-node dual route and return its model clone."""
    patched, = _DualAttentionInstaller().patch(model, run_nonce=0, secondary_device=secondary_device)
    return patched
