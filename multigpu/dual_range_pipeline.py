"""Bounded two-slot host pipeline for projected dual-attention ranges.

The secondary owner exports CPU metadata only. A primary CUDA event protects
each pinned slot until its H2D read is complete. Primary math remains ordered
on its existing stream. A separate H2D stream, when enabled, also waits for
the last FP32 add before reusing the primary return buffer.
"""
from dataclasses import dataclass, field
import time
import torch


def host_partial(pool, slot):
    return getattr(pool, 'partials', (pool.partial,))[slot]


@dataclass
class PhaseTiming:
    """Temporary events stay on their owning device; stored reports are CPU."""
    primary: object
    records: list = field(default_factory=list)
    started: float = 0.0
    primary_pairs: list = field(default_factory=list, repr=False)
    transfer_pairs: list = field(default_factory=list, repr=False)

    def events(self):
        return tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))

    def finish(self):
        torch.cuda.synchronize(self.primary)
        wall_ms = (time.perf_counter() - self.started) * 1000
        compute = sum(a.elapsed_time(b) for a, b in self.primary_pairs)
        transfer = sum(a.elapsed_time(b) for a, b in self.transfer_pairs)
        secondary_compute = sum(record['compute_ms'] for record in self.records)
        secondary_transfer = sum(record['transfer_ms'] for record in self.records)
        report = dict(phase_wall_ms=wall_ms, primary_compute_ms=compute,
            primary_transfer_merge_ms=transfer, secondary_compute_ms=secondary_compute,
            secondary_d2h_ms=secondary_transfer, ranges=len(self.records),
            primary_uncovered_ms=max(0., wall_ms-compute-transfer),
            secondary_uncovered_ms=max(0., wall_ms-secondary_compute-secondary_transfer))
        self.primary_pairs.clear();self.transfer_pairs.clear();self.records.clear()
        return report


def _rows(buffer, count, width):
    # Reuse the admitted pinned and device slots. Only transfer the peer's
    # actual columns. Slicing a row-major slot by columns would add a stride.
    if (not 0 < width <= buffer.shape[1] or not 0 < count <= buffer.shape[0]
            or not buffer.is_contiguous() or buffer.dtype != torch.float32):
        raise RuntimeError('W6A8 range outside admitted return storage')
    return buffer.view(-1)[:count*width].view(count,width)


def _wire(buffer, count, width, half):
    view = _rows(buffer, count, width)
    if half:
        return view.view(torch.float16).view(-1)[:count*width].view(count, width)
    return view


def stage_secondary(part, pool, slot, device, *, profile=False, layout=None):
    """Called only by the secondary owner; return timing scalars, never tensors."""
    if profile:
        transfer_start = torch.cuda.Event(enable_timing=True)
        transfer_end = torch.cuda.Event(enable_timing=True)
        transfer_start.record()
    host = host_partial(pool, slot)
    count = int(part.shape[0])
    if count > int(host.shape[0]):
        raise RuntimeError('secondary query range exceeds admitted host slot')
    if layout is not None and part.dtype == torch.float16:
        if layout.readout is not None or part.device != layout.device or part.shape != (count,layout.width):
            raise RuntimeError('Unexpected W6A8 peer video rows')
        _wire(host,count,layout.width,True).copy_(part, non_blocking=True)
    elif layout is not None:
        _rows(host,count,layout.width).copy_(layout.check(part), non_blocking=True)
    else:
        host[:count].copy_(part, non_blocking=True)
    if profile:transfer_end.record()
    torch.cuda.synchronize(device)
    return None if not profile else float(transfer_start.elapsed_time(transfer_end))


def run_ranges(**kwargs):
    # Fences must belong to the primary, including reversed device order.
    with torch.cuda.device(kwargs['primary']):
        return _run_ranges(**kwargs)


def _return_copy_stream(primary):
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        stream = torch.cuda.Stream(device=primary)
        stream.wait_stream(torch.cuda.current_stream(primary))
        return stream
    except torch.cuda.OutOfMemoryError:
        return None


def _run_ranges(*, tokens, primary, pool, returned, target, transaction,
               next_primary, next_secondary, submit, pipeline=True,
               timing=None, secondary_timing=None,residual_sink=None, overlap_return=False, layout=None):
    """Run bounded projected ranges, draining all work before error cleanup.

    No device-1 tensor or event may be returned by next_secondary. The callback
    accepts a host slot index and returns (start, count) with an optional half-wire flag.
    """
    slots = len(getattr(pool, 'partials', (pool.partial,)))
    if slots == 1 and getattr(pool, 'attention_slots', None) == 1:
        # The existing blocking path fences the single slot before reuse.
        pipeline = False
    if pipeline and slots < 2:
        raise RuntimeError('dual pipeline requires two admitted pinned slots')
    copy_stream = None
    consumed = None
    if overlap_return and pipeline and timing is None and residual_sink is None:
        copy_stream = _return_copy_stream(primary)
    if copy_stream is not None:
        compute_stream = torch.cuda.current_stream(primary)
    pending = None
    fences = [None] * slots
    merge = None
    from ..quantization import fp8_relay
    relay=isinstance(layout,fp8_relay.Return)
    if (layout is None or relay) and torch.is_tensor(target) and target.is_cuda and residual_sink is None:
        from . import dual_io
        merge = dual_io.output_ops(target, residual_sink)
    cursor = 0
    slot = 0
    if timing is not None:timing.started = time.perf_counter()
    try:
        if pipeline:pending = submit(next_secondary, slot)
        while cursor < int(tokens):
            if not pipeline:pending = submit(next_secondary, 0)
            if timing is not None:
                pair = timing.events();pair[0].record()
            start, part = next_primary()
            if timing is not None:
                pair[1].record();timing.primary_pairs.append(pair)
            secondary_start, secondary_count, *wire = pending.result()
            if wire and (layout is None or len(wire) != 1 or wire[0] is not True):
                raise RuntimeError('Unexpected dual return format')
            pending = None
            if timing is not None:
                timing.records.append(dict(secondary_timing()))
            count = int(part.shape[0])
            if start != cursor or secondary_start != cursor or count != secondary_count:
                raise RuntimeError('dual attention ranges returned different query rows')
            if count <= 0 or count > pool.query_chunk or cursor+count > int(tokens):
                raise RuntimeError('dual attention query range exceeds admitted pool')
            following = (slot+1) % slots
            if pipeline and cursor+count < int(tokens):
                # Protect the H2D read from the previous use of this slot.
                if fences[following] is not None:fences[following].synchronize()
                pending = submit(next_secondary, following)
            if timing is not None:
                pair = timing.events();pair[0].record()
            if layout is not None:
                from ..quantization.video_w6_native import INNER
                width = INNER - layout.width
                view = _wire(returned, count, width, bool(wire))
                host_rows = _wire(host_partial(pool, slot), count, width, bool(wire))
            else:
                view = returned[:count]
                host_rows = host_partial(pool, slot)[:count]
            if copy_stream is not None:
                # One device return buffer: wait until the previous add has read it.
                with torch.cuda.stream(copy_stream):
                    if consumed is not None:
                        copy_stream.wait_event(consumed)
                    view.copy_(host_rows, non_blocking=True)
                    fence = copy_stream.record_event()
                compute_stream.wait_event(fence)
                fences[slot] = fence
            else:
                view.copy_(host_rows, non_blocking=True)
                if pipeline:
                    fence = torch.cuda.Event()
                    fence.record()
                    fences[slot] = fence
                else:
                    torch.cuda.synchronize(primary)
            if relay:
                view=fp8_relay.project(layout,view,cursor)
            merged = merge is not None and merge.merge(part, view, None, None, target[cursor:cursor+count])
            if layout is not None and not relay:
                part = layout.readout.joint(layout.check(part), view)
            elif not merged:
                part.add_(view)
            if copy_stream is not None:
                consumed = compute_stream.record_event()
            if not merged:
                part.mul_(16.)
                if residual_sink is None:target[cursor:cursor+count].copy_(part)
                else:residual_sink.apply(cursor,part)
            transaction.mark_partial_target_write()
            if timing is not None:
                pair[1].record();timing.transfer_pairs.append(pair)
            del part, view
            cursor += count
            if pipeline:slot = following
        if timing is None:
            return None
        report = timing.finish()
        report['head_return'] = layout is not None
        return report
    except BaseException:
        if pending is not None:
            try:pending.result()
            except Exception:pass
        for fence in fences:
            if fence is not None:
                try:fence.synchronize()
                except Exception:pass
        raise
    finally:
        if copy_stream is not None:
            copy_stream.synchronize()
