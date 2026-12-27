"""Prepare matched LoRA shards concurrently using the existing transfer pool.

Only CPU tensors enter the graph worker. The staged FP32 columns are the
authority for each ordered LoRA check. Temporary CPU views die with this call.
"""
from dataclasses import dataclass, replace
import torch

from ..quantization import fp8_output_projection as fp

OPTION = 'v100_h3_overlap_lora_setup'


def allowed(options, left, right):
    return (options.get(OPTION, True)
            and isinstance(left, fp.MergedScale) and isinstance(right, fp.MergedScale)
            and type(left.factors) is type(right.factors)
            and (left.factors is None or isinstance(left.factors, (fp.HostFactors, fp.HostStack))))


def _base(scale):
    factors = scale.factors
    return factors.base if isinstance(factors, fp.HostFactors) else factors.parts[0].base


def _pin_base(scale, scratch):
    if scratch is None or _base(scale).is_cuda:
        return scale
    stack = scale.factors
    raw = _base(scale)
    packed = scratch.view(raw.dtype).view(raw.shape)
    packed.copy_(raw)
    if isinstance(stack, fp.HostFactors):
        return replace(scale, factors=replace(stack, base=packed))
    # These views carry the same immutable base, not a cached merged weight.
    parts = tuple(replace(p, base=packed) for p in stack.parts)
    return replace(scale, factors=replace(stack, parts=parts))


def _slots(pool, host, left, right):
    # The FP32 staging prefix is still live. Carve out disjoint byte ranges,
    # prioritizing the device that must also receive the FP32 columns.
    if left.factors is None or right.factors is None:
        return None, None
    raw = getattr(pool, 'raw', None)
    if (not isinstance(raw, torch.Tensor) or raw.device.type != 'cpu'
            or raw.dtype != torch.uint8 or raw.ndim != 1 or not raw.is_contiguous()
            or not raw.is_pinned() or host.data_ptr() != raw.data_ptr()
            or not host.is_contiguous()):
        return None, None
    spare = raw[host.numel() * host.element_size():]
    a = _base(left).numel()
    b = _base(right).numel()
    if spare.numel() < b:
        return None, None
    return (spare[b:b+a] if spare.numel() >= b+a else None), spare[:b]


@dataclass(frozen=True)
class Transfer:
    host: torch.Tensor
    left: fp.MergedScale | None
    right: fp.MergedScale
    scratch: torch.Tensor | None


def stage(source, pool, left, right):
    host = pool.raw_view(source.dtype, tuple(source.shape))
    first, second = _slots(pool, host, left, right)
    try:
        host.copy_(source, non_blocking=True)
        left = _pin_base(left, first)
    finally:
        # Do not hand an unfinished D2H copy to the worker or a retry.
        torch.cuda.synchronize(source.device)
    return Transfer(host, left, right, second)


def receive(device, transfer):
    from ..quantization.fp8_relay import Request
    if isinstance(transfer,Request):return fp.HeadRows(device,transfer.width)
    from ..quantization import fp8_peer
    if isinstance(transfer,fp8_peer.Packet):
        return fp8_peer.receive(device,transfer)
    with torch.cuda.device(device):
        dense = torch.empty(transfer.host.shape, dtype=transfer.host.dtype, device=device)
        try:
            dense.copy_(transfer.host, non_blocking=True)
            right = _pin_base(transfer.right, transfer.scratch)
            return fp.prepare(dense, right)
        finally:
            # Drain H2D even on OOM, validation failure or a native fallback.
            torch.cuda.synchronize(device)


def finish(out0, transfer, submit):
    # The graph worker stores its result in its actor and returns None.
    # The ordinary dual worker returns the secondary projection directly.
    future = submit(replace(transfer,left=None))
    try:
        primary = fp.prepare(out0, transfer.left)
    finally:
        # The caller may reclaim this pool for norms as soon as we unwind.
        secondary = future.result()
    return primary, secondary
