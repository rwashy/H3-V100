"""Overlap D2H and H2D through two disjoint, already admitted pinned buffers."""
import torch

OPTION = 'v100_h3_staged_inputs'
DEFAULT = True
HALF_WIRE = True
MIB = 2**20

def slots(pool, source, options):
    if (not options.get(OPTION, DEFAULT) or type(source) is not torch.Tensor or source.ndim != 2
            or source.dtype not in (torch.float16, torch.float32) or not source.is_cuda
            or not source.is_contiguous() or source.nbytes < 64*MIB
            or not pool.input.is_pinned() or not pool.raw.is_pinned()
            or torch.cuda.is_current_stream_capturing()):
        return None
    # Input and weights use the same two independent reservations in different
    # phases. 21/42 MiB correspond to 2048/4096 packed rows at hidden=5376.
    limit = (21 if source.nbytes < 256*MIB else 42) * MIB
    cols = source.size(1)
    count = min(limit, pool.input.nbytes, pool.raw.nbytes) // (cols * source.element_size())
    if count < 1 or len(source) <= count:
        return None
    first = pool.input.view(-1).view(source.dtype)[:count*cols].view(count, cols)
    return (first, pool.raw_view(source.dtype, (count, cols)))

def stage(source, buffers, submit):
    """submit schedules a blocking H2D on the secondary owner, returning a future."""
    rows = len(buffers[0])
    flight = None
    try:
        stream = torch.cuda.current_stream(source.device)
        for i, a in enumerate(range(0, len(source), rows)):
            b = min(len(source), a + rows)
            host = buffers[i & 1][:b-a]
            host.copy_(source[a:b], non_blocking=True)
            stream.synchronize()
            if flight is not None:
                flight.result()
                flight = None
            flight = submit(a, b, host)
    finally:
        if flight is not None:
            flight.result()

def stage_direct(source, destination, buffers):
    """Non-graph path. Neither device context owns the other device's stream."""
    src = torch.cuda.current_stream(source.device)
    dst = torch.cuda.current_stream(destination.device)
    rows = len(buffers[0])
    try:
        for i, a in enumerate(range(0, len(source), rows)):
            b = min(len(source), a + rows)
            host = buffers[i & 1][:b-a]
            host.copy_(source[a:b], non_blocking=True)
            src.synchronize()
            if i:
                dst.synchronize()
            destination[a:b].copy_(host, non_blocking=True)
    finally:
        dst.synchronize()
