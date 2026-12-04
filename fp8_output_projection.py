"""Scoped FP32-output tensor-core readout for H3 video on Volta."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from .weight_profile import FP8_E4M3_PROFILE, weight_profile_from_options

OPTION = 'v100_h3_fp8_output_projection'
PATCHED = 'v100_h3_patched_output_weights'
MERGED = 'v100_h3_fast_merged_output'
FACTORIZED = 'v100_h3_factorized_lora_output'
_RESIDUAL_FACTOR = 4096.


@dataclass(frozen=True)
class HostFactors:
    base: torch.Tensor
    down: torch.Tensor
    up: torch.Tensor
    base_scale: float
    gain: float


@dataclass(frozen=True)
class MergedScale:
    value: float
    factors: HostFactors | None = None


def _host_factors(linear):
    patch = getattr(linear, 'weight_lowvram_function', None)
    patches = getattr(patch, 'patches', None)
    if not isinstance(patches, dict) or not getattr(patch, 'is_lowvram_patch', False):
        return None
    entries = patches.get(getattr(patch, 'key', None), ())
    if not isinstance(entries, (list, tuple)) or len(entries) != 1:
        return None
    if not isinstance(entries[0], (list, tuple)) or len(entries[0]) != 5:
        return None
    strength, adapter, model_strength, offset, function = entries[0]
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
    if base is None or base.dtype != torch.float8_e4m3fn or scale is None or scale.numel() != 1:
        return None
    if any(not isinstance(x, torch.Tensor) or x.ndim != 2 or x.device.type != 'cpu' for x in (base, down, up)):
        return None
    rank = down.shape[0]
    if not 0 < rank <= 128 or up.shape != (base.shape[0], rank) or down.shape[1] != base.shape[1]:
        return None
    base_scale = float(scale)
    gain = float(strength) * (float(alpha) / rank if alpha is not None else 1.)
    if not (math.isfinite(base_scale) and base_scale > 0 and math.isfinite(gain)):
        return None
    return HostFactors(base, down, up, base_scale, gain)


def head_scale(scale, start_head, stop_head, width):
    if not isinstance(scale, MergedScale) or scale.factors is None:
        return scale
    host = scale.factors
    columns = slice(start_head * width, stop_head * width)
    return MergedScale(scale.value, HostFactors(host.base[:, columns], host.down[:, columns],
                                               host.up, host.base_scale, host.gain))


def checkpoint_scale(linear, options):
    merged = bool(options.get(PATCHED) and options.get(MERGED))
    if (not options.get(OPTION, False)
            or (options.get(PATCHED, False) and not merged)
            or weight_profile_from_options(options) != FP8_E4M3_PROFILE
            or options.get('v100_h3_image_no_audio')
            or options.get('v100_h3_token_refiner_attention')
            or getattr(linear, 'quant_format', None) != 'float8_e4m3fn'
            or getattr(linear, 'bias', None) is not None
            or getattr(linear, 'pre_quant_scale', None) is not None
            or (getattr(linear, 'weight_lowvram_function', None) is not None and not merged)
            or getattr(linear, 'weight_function', None)
            or torch.backends.cuda.matmul.allow_fp16_accumulation):
        return None
    source = getattr(linear, 'weight', None)
    if merged:
        # A resident VBAR page may have been requantized with its own scale.
        # Only the scale hint is used. The effective matrix comes from Comfy's cast.
        resident = getattr(linear, '_v_weight', None)
        if getattr(getattr(resident, '_params', None), 'scale', None) is not None:
            source = resident
    params = getattr(source, '_params', None)
    scale = getattr(params, 'scale', None)
    if scale is None or scale.numel() != 1:
        return None
    value = float(scale)
    if not math.isfinite(value) or value <= 0:
        return None
    if merged:
        return MergedScale(value, _host_factors(linear) if options.get(FACTORIZED, True) else None)
    return value


@dataclass
class Prepared:
    dense: torch.Tensor
    raw: torch.Tensor
    scale: float
    correction: torch.Tensor | None = None
    adapter: tuple[torch.Tensor, torch.Tensor, float] | None = None

    @property
    def device(self):
        return self.dense.device


def _all_finite(matrix):
    minimum, maximum = torch.aminmax(matrix)
    return bool((minimum.isfinite() & maximum.isfinite()).item())


def _prepare_factorized(dense, host):
    """Accept the adapter only when it reconstructs Comfy's effective shard exactly."""
    if host.base.shape != dense.shape:
        return None
    base = host.base.contiguous().to(dense.device).half()
    down = host.down.contiguous().to(device=dense.device, dtype=torch.float32)
    up = host.up.to(device=dense.device, dtype=torch.float32)
    delta = (up @ down).mul_(host.gain)
    delta.add_(base.float().mul_(host.base_scale))
    if not torch.equal(delta, dense) or not _all_finite(delta):
        return None
    del delta
    # Scaling by a binary power retains small BF16 factors when representable.
    lift = 4096.
    half = (down * lift).half()
    if torch.equal(half.float().mul_(1. / lift), down):
        down, gain = half, host.gain / lift
    else:
        gain = host.gain
    return Prepared(dense, base, host.base_scale, adapter=(down, up, gain))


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


def prepare(dense, scale):
    """Prepare a video readout for one layer on its owning device."""
    if scale is None or dense.device.type != 'cuda' or dense.dtype != torch.float32:
        return dense
    if torch.cuda.get_device_capability(dense.device) != (7, 0):
        return dense
    free, _ = torch.cuda.mem_get_info(dense.device)
    merged = isinstance(scale, MergedScale)
    # Merged preparation can hold high, low and one FP32 residual simultaneously.
    if free < dense.numel() * (9 if merged else 6) + 512 * 1024**2:
        return dense
    try:
        if merged:
            if scale.factors is not None and free > dense.numel() * 12 + 512 * 1024**2:
                try:
                    result = _prepare_factorized(dense, scale.factors)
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
        return result.mul_(weight.scale).addmm_(small, up.T, alpha=gain)
    if weight.correction is not None:
        result.add_(torch.mm(rows, weight.correction.T, out_dtype=torch.float32),
                    alpha=1. / _RESIDUAL_FACTOR)
    return result.mul_(weight.scale)


def project(rows, weight, start, audio_ranges, *, half_source):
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
