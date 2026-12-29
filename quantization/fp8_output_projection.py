"""Scoped FP32-output tensor-core readout for H3 video on Volta."""
from contextvars import ContextVar
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from .video_w6_native import HeadRows, Readout, eligible as w6_native_allowed
from .weight_profile import INT8_CONVROT_PROFILE, WEIGHT_PROFILE_OPTION_KEY, FP8_E4M3_PROFILE, W6A8_PROFILE, weight_profile_from_options

OPTION = 'v100_h3_fp8_output_projection'
PATCHED = 'v100_h3_patched_output_weights'
MERGED = 'v100_h3_fast_merged_output'
SINGLE = 'v100_h3_single_merged_output'
FACTORIZED = 'v100_h3_factorized_lora_output'
STACKED = 'v100_h3_stacked_lora_output'
_RESIDUAL_FACTOR = 4096.
_STACK_MAX_RANK = 256
_VERIFY_ROWS = 512
UPCOMING_PAIR = ContextVar('h3_fp8_upcoming_pair', default=None)
_ADVANCED = 'fp8_projection_pair_advanced'

# Dual-shard admission is unchanged. The full-width single-card route has
# different validation costs and a different cost for the up projection.
def _stack_setup_rows(count):
    return 2048 * (24 + 4 * (count - 2))


@dataclass(frozen=True)
class HostFactors:
    base: torch.Tensor
    down: torch.Tensor
    up: torch.Tensor
    base_scale: float
    gain: float


@dataclass(frozen=True)
class HostStack:
    parts: tuple[HostFactors, ...]
    rows: int
    rank: int


@dataclass(frozen=True)
class MergedScale:
    value: float
    factors: HostFactors | HostStack | None = None


@dataclass(frozen=True)
class W6Readout(MergedScale):
    """Dispatch token for dense ConvRot shard preparation. No FP8 source or LoRA factors."""
    value: float = 1.


def _w6_merged(linear, options):
    """Never replace an unpatched checkpoint's native activation/weight path."""
    if getattr(linear, 'weight_function', None):
        # convrot_allowed has already verified that this is our single local wrapper.
        return True
    if getattr(linear, 'weight_lowvram_function', None) is None:
        return False
    from .lora_precision import _policy
    return _policy(linear, torch.float32, torch.device('cuda'), options) in ('pinned', 'direct')


def convrot_allowed(linear, options):
    """Use the effective dense matrix only. Never treat INT8 bytes as W6 or FP8."""
    int8 = options.get(WEIGHT_PROFILE_OPTION_KEY) == INT8_CONVROT_PROFILE
    from .grouped_cast import compatible_functions
    return (((int8 and getattr(linear, 'quant_format', None) == 'int8_tensorwise'
              and getattr(linear, 'comfy_force_cast_weights', False)
              and hasattr(linear, '_forward'))
             or (weight_profile_from_options(options) == W6A8_PROFILE
                 and options.get('v100_h3_w6_shared_readout', True)
                 and getattr(linear, 'quant_format', None) == 'w6a8_int8'))
            and getattr(linear, 'bias', None) is None
            and getattr(linear, 'pre_quant_scale', None) is None
            and getattr(linear, '_combined_linear', None) is None
            and compatible_functions(linear)
            and not getattr(linear, 'bias_function', None)
            and not getattr(linear, '_forward_hooks', None) and not getattr(linear, '_forward_pre_hooks', None)
            and 'forward' not in vars(linear)
            and not options.get('v100_h3_image_no_audio')
            and not options.get('v100_h3_token_refiner_attention') and not torch.is_grad_enabled()
            and not torch.nn.modules.module._global_forward_hooks
            and not torch.nn.modules.module._global_forward_pre_hooks
            and (int8 or _w6_merged(linear, options)))


@dataclass(frozen=True)
class SingleScale:
    """Full-width LoRA only. Failed checks use the original dense projection."""
    factors: HostFactors | HostStack


def _single_min_rows(count, rank, inputs, outputs):
    """Conservative SM70 setup allowance, rounded up to whole 2048-row batches."""
    if min(count, rank, inputs, outputs) <= 0 or rank > _STACK_MAX_RANK:
        return math.inf
    cost = rank * (1. / outputs + 5. / inputs)
    if cost >= 1.:
        return math.inf
    # One set of full-width factors, two more setup batches per extra LoRA.
    # Leave one batch beyond the rounded estimate for setup timing variation.
    batches = math.ceil((4 + 2 * (count - 1)) / (1. - cost)) + 1
    # The verified single-adapter setup amortizes in three batches on wide SM70 readouts.
    if count == 1 and rank <= 128 and min(inputs, outputs) >= 4096:
        batches = (batches+1)//2
    return 2048 * batches


def _host_factors(linear, video_rows=0, *, single=False, stacked=True):
    patch = getattr(linear, 'weight_lowvram_function', None)
    patches = getattr(patch, 'patches', None)
    if not isinstance(patches, dict) or not getattr(patch, 'is_lowvram_patch', False):
        return None
    entries = patches.get(getattr(patch, 'key', None), ())
    if not isinstance(entries, (list, tuple)) or not entries:
        return None
    if len(entries) == 1 and not single:
        return _host_factor(linear, entries[0])
    if len(entries) > 1 and not stacked:
        return None
    if len(entries) > _STACK_MAX_RANK or (not single and video_rows < _stack_setup_rows(len(entries))):
        return None
    parts = []
    total_rank = 0
    for entry in entries:
        part = _host_factor(linear, entry)
        if (part is None or abs(part.gain) > torch.finfo(torch.float32).max
                or any(x.layout != torch.strided or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                       for x in (part.up, part.down))):
            return None
        total_rank += part.down.shape[0]
        if total_rank > _STACK_MAX_RANK:
            return None
        parts.append(part)
    if single:
        outputs, inputs = parts[0].base.shape
        if video_rows < _single_min_rows(len(parts), total_rank, inputs, outputs):
            return None
        if len(parts) == 1:
            return parts[0]
    return HostStack(tuple(parts), video_rows, total_rank)


def _host_factor(linear, entry):
    if not isinstance(entry, (list, tuple)) or len(entry) != 5:
        return None
    strength, adapter, model_strength, offset, function = entry
    from comfy.weight_adapter.lora import LoRAAdapter
    if type(adapter) is not LoRAAdapter or model_strength != 1 or offset is not None or function is not None:
        return None
    weights = getattr(adapter, 'weights', None)
    if not isinstance(weights, (list, tuple)) or len(weights) != 6:
        return None
    up, down, alpha, mid, dora, reshape = weights
    if mid is not None or dora is not None or reshape is not None:
        return None
    base = getattr(linear.weight, '_qdata', None)
    scale = getattr(getattr(linear.weight, '_params', None), 'scale', None)
    if (not isinstance(base, torch.Tensor) or base.dtype != torch.float8_e4m3fn
            or not isinstance(scale, torch.Tensor) or scale.numel() != 1 or scale.is_meta or scale.is_complex()):
        return None
    if any(not isinstance(x, torch.Tensor) or x.ndim != 2 or x.device.type != 'cpu' for x in (base, down, up)):
        return None
    rank = down.shape[0]
    if not 0 < rank <= 128 or up.shape != (base.shape[0], rank) or down.shape[1] != base.shape[1]:
        return None
    try:
        base_scale = float(scale)
        gain = float(strength) * (float(alpha) / rank if alpha is not None else 1.)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(base_scale) and base_scale > 0 and math.isfinite(gain)):
        return None
    return HostFactors(base, down, up, base_scale, gain)


def _stack_worthwhile(stack, inputs, outputs):
    # Compare one full FP16 correction with down (FP16) and up (FP32).
    # Both cards prepare and verify their shards serially before parallel readout.
    if inputs <= 0 or outputs <= 0:
        return False
    cost = stack.rank * (1. / outputs + 5. / inputs)
    setup_rows = _stack_setup_rows(len(stack.parts))
    return cost < 1. and stack.rows * (1. - cost) >= setup_rows


def head_scale(scale, start_head, stop_head, width, *, owner=None):
    if not isinstance(scale, MergedScale) or scale.factors is None:
        return scale
    host = scale.factors
    columns = slice(start_head * width, stop_head * width)
    if owner is not None and isinstance(host,HostFactors):
        from .fp8_readout_reuse import bind
        host=bind(owner,host,primary=True)
    def shard(part):
        return HostFactors(part.base[:, columns], part.down[:, columns],
                           part.up, part.base_scale, part.gain)
    if isinstance(host, HostStack):
        outputs, full = host.parts[0].base.shape
        local = (stop_head - start_head) * width
        if not _stack_worthwhile(host, min(local, full - local), outputs):
            return MergedScale(scale.value)
        return MergedScale(scale.value, HostStack(tuple(shard(p) for p in host.parts), host.rows, host.rank))
    return MergedScale(scale.value, shard(host))


def _projection_enabled(options):
    return (options.get(OPTION, False)
            and (not options.get(PATCHED) or options.get(MERGED))
            and weight_profile_from_options(options) == FP8_E4M3_PROFILE
            and not options.get('v100_h3_image_no_audio')
            and not options.get('v100_h3_token_refiner_attention')
            and not torch.backends.cuda.matmul.allow_fp16_accumulation)


def _prepare_bytes(elements, merged, factorized=False):
    # The adapter check historically required strictly more than this budget.
    if factorized:
        return 512 * 1024**2 + elements * 12 + 1
    return 512 * 1024**2 + elements * (9 if merged else 6)


def graph_projection_hint(options, elements):
    """Optional cast headroom. Only checkpoint_scale/prepare can authorize a path."""
    if not _projection_enabled(options):
        return 0
    merged = bool(options.get(PATCHED) and options.get(MERGED))
    return _prepare_bytes(elements, merged, merged and options.get(FACTORIZED, True))


def checkpoint_scale(linear, options, *, video_rows=0):
    if (video_rows >= 1024 and (options.get(WEIGHT_PROFILE_OPTION_KEY) == INT8_CONVROT_PROFILE
                               or options.get('v100_h3_w6_fast_readout', True))
            and convrot_allowed(linear, options) and not torch.backends.cuda.matmul.allow_fp16_accumulation):
        return W6Readout()
    merged = bool(options.get(PATCHED) and options.get(MERGED))
    if (not _projection_enabled(options)
            or getattr(linear, 'quant_format', None) != 'float8_e4m3fn'
            or getattr(linear, 'bias', None) is not None
            or getattr(linear, 'pre_quant_scale', None) is not None
            or getattr(linear, '_combined_linear', None) is not None
            or 'forward' in getattr(linear, '__dict__', {})
            or getattr(linear, '_forward_hooks', None) or getattr(linear, '_forward_pre_hooks', None)
            or getattr(linear, 'bias_function', None)
            or (getattr(linear, 'weight_lowvram_function', None) is not None and not merged)
            or getattr(linear, 'weight_function', None)):
        return None
    source = getattr(linear, 'weight', None)
    if merged and options.get(SINGLE, False):
        if not options.get(FACTORIZED, True):
            return None
        factors = _host_factors(linear, video_rows, single=True, stacked=options.get(STACKED, True))
        return SingleScale(factors) if factors is not None else None
    if merged:
        # A resident VBAR page may have been requantized with its own scale.
        # Only the scale hint is used. The effective matrix comes from Comfy's cast.
        resident = getattr(linear, '_v_weight', None)
        if getattr(getattr(resident, '_params', None), 'scale', None) is not None:
            source = resident
    params = getattr(source, '_params', None)
    scale = getattr(params, 'scale', None)
    if not isinstance(scale, torch.Tensor) or scale.numel() != 1 or scale.is_meta or scale.is_complex():
        return None
    value = float(scale)
    if not math.isfinite(value) or value <= 0:
        return None
    if merged:
        rows = video_rows if options.get(STACKED, True) else 0
        return MergedScale(value, _host_factors(linear, rows) if options.get(FACTORIZED, True) else None)
    return value


@dataclass
class Prepared:
    dense: torch.Tensor
    raw: torch.Tensor
    scale: float
    correction: torch.Tensor | None = None
    adapter: tuple[torch.Tensor, torch.Tensor, float | torch.Tensor] | None = None

    @property
    def device(self):
        return self.dense.device


def _all_finite(matrix):
    minimum, maximum = torch.aminmax(matrix)
    return bool((minimum.isfinite() & maximum.isfinite()).item())


def _matches_tiled(dense, raw, scale, terms, tile_rows):
    """Validate every FP32 weight in patch order, with one device-side verdict."""
    from ..native.volta_fast import verify
    result=verify(dense,raw,scale,terms,tile_rows)
    if result is not None:
        return result
    minimum, maximum = torch.aminmax(dense)
    good = minimum.isfinite() & maximum.isfinite()
    for first in range(0, dense.shape[0], tile_rows):
        sl = slice(first, first + tile_rows)
        check = raw[sl].float().mul_(scale)
        for up, down, gain in terms:
            check.add_((up[sl] @ down).mul_(gain))
        good.logical_and_(check.eq(dense[sl]).all())
        del check
    return bool(good.item())


def _prepare_factorized(dense, host, *, tile_rows=None):
    """Accept the adapter only when it reconstructs Comfy's effective shard exactly."""
    if host.base.shape != dense.shape:
        return None
    base = host.base.contiguous().to(dense.device).half()
    down = host.down.contiguous().to(device=dense.device, dtype=torch.float32)
    up = host.up.to(device=dense.device, dtype=torch.float32)
    match = None
    if tile_rows is None:
        from ..native.volta_fast import verify
        match = verify(dense,base,host.base_scale,((up,down,host.gain),),len(dense))
        if match is False:
            return None
    if tile_rows is None and match is None:
        delta = (up @ down).mul_(host.gain)
        delta.add_(base.float().mul_(host.base_scale))
        if not torch.equal(delta, dense) or not _all_finite(delta):
            return None
        del delta
    elif tile_rows is not None and not _matches_tiled(dense, base, host.base_scale, ((up, down, host.gain),), tile_rows):
        return None
    # Scaling by a binary power retains small BF16 factors when representable.
    lift = 4096.
    half = (down * lift).half()
    if torch.equal(half.float().mul_(1. / lift), down):
        down, gain = half, host.gain / lift
    else:
        gain = host.gain
    return Prepared(dense, base, host.base_scale, adapter=(down, up, gain))


def _prepare_stack(dense, stack, *, tile_rows=None):
    """Validate the original ordered merge before changing the GEMM order."""
    first = stack.parts[0]
    if first.base.shape != dense.shape or (tile_rows is None and not _stack_worthwhile(stack, dense.size(1), dense.size(0))):
        return None
    raw = first.base.contiguous().to(dense.device).half()
    check = raw.float().mul_(first.base_scale) if tile_rows is None else None
    downs, ups, gains = [], [], []
    for part in stack.parts:
        down = part.down.contiguous().to(dense.device).float()
        up = part.up.to(dense.device).float()
        if check is not None:
            check.add_((up @ down).mul_(part.gain))
        downs.append(down)
        ups.append(up)
        gains.extend([part.gain] * down.size(0))
    if tile_rows is None:
        if not torch.equal(check, dense) or not _all_finite(check):
            return None
    else:
        terms = tuple((u,d,p.gain) for u,d,p in zip(ups,downs,stack.parts))
        if not _matches_tiled(dense, raw, first.base_scale, terms, tile_rows):
            return None
        del terms
    del check
    # Choose an exact common binary shift, including tiny BF16 coefficients.
    # Reject a lossy cast instead of paying for a wide FP32 down projection.
    down = torch.cat(downs, dim=0)
    del downs
    peak = float(down.abs().amax())
    if not math.isfinite(peak) or peak == 0.:
        return None
    lift = math.ldexp(1., min(24, 15 - math.frexp(peak)[1]))
    half = (down * lift).half()
    if not torch.equal(half.float().mul_(1. / lift), down):
        return None
    multipliers = torch.tensor(gains, dtype=torch.float32, device=dense.device)
    gain = multipliers / lift
    if not torch.equal(gain * lift, multipliers) or not _all_finite(gain):
        return None
    return Prepared(dense, raw, first.base_scale, adapter=(half, torch.cat(ups, dim=1), gain))


def _prepare_merged(dense, scale):
    """Represent the effective FP32 matrix without rereading or reapplying LoRA."""
    # Rounding the scale down to a power of two can nearly double its reciprocal.
    if scale < 2 * _RESIDUAL_FACTOR / torch.finfo(torch.float32).max or not _all_finite(dense):
        return dense
    high = (dense / scale).half()
    residual = high.float().mul_(scale)
    if torch.equal(residual, dense):
        return Prepared(dense, high, scale)
    # A power-of-two scale preserves binary mantissas. It also detects an
    # effective FP16/BF16 weight without introducing scalar-rounding error.
    unit = math.ldexp(1., math.frexp(scale)[1] - 1)
    if unit != scale:
        torch.div(dense, unit, out=residual)
        high.copy_(residual)
        residual.copy_(high).mul_(unit)
        if torch.equal(residual, dense):
            return Prepared(dense, high, unit)
    scale = unit
    residual.neg_().add_(dense).mul_(_RESIDUAL_FACTOR / scale)
    correction = residual.half()
    if not _all_finite(correction):
        return dense
    return Prepared(dense, high, scale, correction)


def _single_prepare_bytes(shape, rank):
    # FP8 source + FP16 base during conversion, or base + two FP32 tiles.
    # Include FP32 factors, concatenation and conversion, and the usual reserve.
    outputs, inputs = shape
    elems = outputs * inputs
    work = 2 * elems + max(elems, 8 * inputs * min(_VERIFY_ROWS, outputs))
    return 512 * 1024**2 + work + 12 * rank * (inputs + outputs)


def _single_room(dense, required, free, options):
    if free >= required:
        return True
    if options is None:
        return False
    from ..memory.runtime_memory import memory_snapshot, request_cuda_headroom
    snapshot = memory_snapshot(dense.device)
    if snapshot['free_bytes'] + snapshot['reclaimable_bytes'] < required:
        return False
    # The standalone fast path can trim inactive allocator pages only.
    result = request_cuda_headroom(dense.device, options, reason='single-lora-projection',
                                   required_free_bytes=required, snapshot=snapshot,
                                   minimum_reclaimable_mib=1, allow_vbar_release=False,
                                   preserve_overlap=True)
    return result['satisfied']


def _reserve_projection(dense, required, options):
    """Advance only a small part of this block's upcoming FP8 pair demand.

    A hot DynamicVRAM model may still have unpinned pages from the last
    sampler. Do not claim graph capacity, alter the MLP check or force
    projection. A single attempt per sampler bounds paging under pressure.
    """
    pair = UPCOMING_PAIR.get()
    if pair is None or pair[0] is not options or pair[1] != dense.device:
        return False
    from ..memory.runtime_memory import RUNTIME_KEY, memory_snapshot, request_cuda_headroom, MIB
    from ..memory.native_dynamic_vbar import CONTROLLER_KEY, NativeDynamicVBARPolicy
    from ..core.tokenwise_chunking import (EXPERIMENTAL_FP16_KEY, _mlp_weight_pair_driver_target_bytes,
                                    _is_weight_pair_resource_error)
    state = options.get(RUNTIME_KEY)
    controller = options.get(CONTROLLER_KEY)
    if (not isinstance(state, dict) or state.get(_ADVANCED)
            or not isinstance(controller, NativeDynamicVBARPolicy)
            or not controller.enables_weight_pair_reuse
            or not options.get(EXPERIMENTAL_FP16_KEY)
            or weight_profile_from_options(options) != FP8_E4M3_PROFILE
            or torch.is_grad_enabled() or torch.cuda.current_device() != dense.device.index
            or torch.cuda.is_current_stream_capturing()):
        return False
    target = _mlp_weight_pair_driver_target_bytes(pair[2], options)
    if target < required:
        return False
    snapshot = memory_snapshot(dense.device)
    deficit = required - snapshot['free_bytes']
    if deficit <= 0:
        return True
    if deficit > min(256 * MIB, target // 4):
        return False
    try:
        if controller.loaded_size(dense.device) < deficit:
            return False
        state[_ADVANCED] = True
        # _single_room has already tried any sufficient allocator cache.
        # Only request the current shortfall, not the entire MLP budget.
        request_cuda_headroom(
            dense.device, options, reason='single-lora-pair-advance', snapshot=snapshot,
            required_free_bytes=required, allow_vbar_release=True,
            minimum_reclaimable_mib=max(1, math.ceil(deficit / MIB)))
    except (RuntimeError, MemoryError) as exc:
        if isinstance(exc, MemoryError) or _is_weight_pair_resource_error(exc):
            return False
        raise
    return torch.cuda.mem_get_info(dense.device)[0] >= required


def _prepare_single(dense, scale, free, options):
    host = scale.factors
    stacked = isinstance(host, HostStack)
    rank = host.rank if stacked else host.down.shape[0]
    required = _single_prepare_bytes(dense.shape, rank)
    if not (_single_room(dense, required, free, options)
            or _reserve_projection(dense, required, options)):
        return dense
    fn = _prepare_stack if stacked else _prepare_factorized
    if not stacked:
        from .fp8_lookahead import bind
        host=bind(dense,host)
    verified = fn(dense, host, tile_rows=_VERIFY_ROWS)
    # Never pick a second arithmetic decomposition according to transient free
    # memory. A failed or unsupported full-width check keeps Comfy's FP32 result.
    return dense if verified is None else verified


def prepare(dense, scale, *, options=None):
    """Prepare a video readout for one layer on its owning device."""
    if scale is None or dense.device.type != 'cuda' or dense.dtype != torch.float32:
        return dense
    if torch.cuda.get_device_capability(dense.device) != (7, 0):
        return dense
    if isinstance(scale, W6Readout):
        from .video_w6_projection import prepare as prepare_w6
        return prepare_w6(dense)
    free, _ = torch.cuda.mem_get_info(dense.device)
    if isinstance(scale, SingleScale):
        try:
            return _prepare_single(dense, scale, free, options)
        except torch.cuda.OutOfMemoryError:
            return dense
    merged = isinstance(scale, MergedScale)
    # Merged preparation can hold high, low and one FP32 residual simultaneously.
    if free < _prepare_bytes(dense.numel(), merged):
        return dense
    try:
        if merged:
            budget = _prepare_bytes(dense.numel(), True, True)
            stacked = isinstance(scale.factors, HostStack)
            if stacked:
                budget += 8 * scale.factors.rank * sum(dense.shape)
            if scale.factors is not None and free >= budget:
                try:
                    result = (_prepare_stack(dense, scale.factors) if stacked
                              else _prepare_factorized(dense, scale.factors))
                except torch.cuda.OutOfMemoryError:
                    result = None
                if result is not None:
                    return result
            return _prepare_merged(dense, scale.value)
        raw = (dense / scale).half()
        if torch.equal(raw.float().mul_(scale), dense):
            return Prepared(dense, raw, scale)
    except torch.cuda.OutOfMemoryError:
        pass
    return dense


def _video_mm(rows, weight):
    rows = rows.half()
    result = torch.mm(rows, weight.raw.T, out_dtype=torch.float32)
    if weight.adapter is not None:
        down, up, gain = weight.adapter
        if down.dtype == torch.float16:
            small = torch.mm(rows, down.T, out_dtype=torch.float32)
        else:
            small = rows.float() @ down.T
        if isinstance(gain, torch.Tensor):
            return result.mul_(weight.scale).addmm_(small.mul_(gain), up.T)
        return result.mul_(weight.scale).addmm_(small, up.T, alpha=gain)
    if weight.correction is not None:
        result.add_(torch.mm(rows, weight.correction.T, out_dtype=torch.float32),
                    alpha=1. / _RESIDUAL_FACTOR)
    if type(weight.scale) is float and weight.scale == 1.0:
        return result
    return result.mul_(weight.scale)


def joint(weight,audio=None):
    relay=getattr(weight,'relay',None)
    if relay is not None:
        from dataclasses import replace
        return replace(relay,audio=tuple((a,b) for a,b,_ in audio or ()))
    return weight if isinstance(weight, HeadRows) else None


def project(rows, weight, start, audio_ranges, *, half_source):
    if isinstance(weight, HeadRows):
        # Activations need a common row scale across both shards.
        return weight.check(rows)
    if not isinstance(weight, Prepared):
        return F.linear(rows, weight)
    if not half_source:
        return F.linear(rows, weight.dense)
    try:
        return _project_half_rows(rows, weight, start, audio_ranges)
    except torch.cuda.OutOfMemoryError:
        # Release partial outputs and their traceback before retrying the range.
        pass
    return F.linear(rows.float(), weight.dense)


def _project_half_rows(rows, weight, start, audio_ranges):
    stop = start + rows.shape[0]
    overlaps = sorted((max(start, a), min(stop, b)) for a, b in audio_ranges
                      if a < b and a < stop and b > start)
    if not overlaps:
        return _video_mm(rows, weight)
    if len(overlaps) > 1:
        # Head-local audio can be tiled differently on each GPU. Merge only
        # inside this readout, after FP32 overwrites, never across video gaps.
        merged = []
        for a, b in overlaps:
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
            else:
                merged.append((a, b))
        overlaps = merged
    if overlaps == [(start, stop)]:
        return F.linear(rows, weight.dense)
    result = rows.new_empty((len(rows), weight.dense.shape[0]))
    cursor = start
    for a, b in overlaps:
        if cursor < a:
            span = slice(cursor - start, a - start)
            result[span].copy_(_video_mm(rows[span], weight))
        a = max(cursor, a)
        if a < b:
            span = slice(a - start, b - start)
            result[span].copy_(F.linear(rows[span], weight.dense))
        cursor = max(cursor, b)
    if cursor < stop:
        result[cursor - start:].copy_(_video_mm(rows[cursor - start:], weight))
    return result
