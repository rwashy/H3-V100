"""Finish long H3 blocks in windows while retaining one MLP weight pair."""
import torch
import types

from ..native import io_native
from . import grouped_mlp
from .weight_profile import FP8_E4M3_PROFILE, WINDOWED_VIDEO_PROFILES, weight_profile_from_options

ENABLED = True
WINDOW_BYTES = 160 * 1024**2
FRONT_DEFAULT = True
FRONT_OPTION = 'v100_h3_fp8_residual_windows'


def fp8_windows(x, options):
    """Preserve the existing large-input path. Extend only regular video blocks."""
    if weight_profile_from_options(options) != FP8_E4M3_PROFILE or x.ndim != 2:
        return False
    if x.numel() * x.element_size() >= 2 * 1024**3:
        return True
    return (ENABLED and options.get(FRONT_OPTION, FRONT_DEFAULT)
            and x.shape[1] == 5376 and len(x) >= grouped_mlp.MIN_WINDOW_ROWS
            and not options.get('v100_h3_token_refiner_attention')
            and not options.get('v100_h3_image_no_audio'))


def install_final_windows(model, diffusion):
    """Compute the original per-row final modulation into one FP32 output."""
    from comfy.ldm.minimax.model import FinalLayer
    from ..memory.runtime_memory import CONTROLLER_KEY, POLICY_KEY, request_cuda_headroom
    from ..memory.phase_allocation import allocate_with_recovery
    key = 'diffusion_model.final_layer._modulate'
    layer = getattr(diffusion, 'final_layer', None)
    original = getattr(layer, '_modulate', None)
    if (key in model.object_patches or type(layer) is not FinalLayer
            or getattr(original, '__func__', None) is not FinalLayer._modulate):
        return
    opts = model.model_options.get('transformer_options', {})
    controller, policy = opts.get(CONTROLLER_KEY), opts.get(POLICY_KEY)

    def modulate(self, x, shift, scale, seg):
        start, stop, row = seg
        if (not ENABLED or not x.is_cuda or torch.is_grad_enabled()
                or x.ndim != 2 or x.dtype != torch.float32
                or (stop-start)*x.shape[-1]*4 < 2*1024**3
                or not 0 <= start < stop <= x.shape[0]
                or (torch.is_tensor(row) and row.ndim and (row.ndim != 1 or row.numel() != stop-start))
                or self.norm._forward_hooks or self.norm._forward_pre_hooks):
            return original(x, shift, scale, seg)
        # Keep the PDD head and its precision unchanged. Its full input
        # must exist once. Never retry a failed tile with whole modulation.
        row_bytes = x.shape[-1] * x.element_size()
        floor = 16
        indexed = torch.is_tensor(row) and row.ndim != 0
        size = max(floor, WINDOW_BYTES // row_bytes)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            # Retain the existing fixed tiling during CUDA graph capture.
            output = x.new_empty((stop-start, x.shape[-1]))
        else:
            local = {CONTROLLER_KEY: controller, POLICY_KEY: policy}
            _, total = torch.cuda.mem_get_info(x.device)
            reserve = max(512 << 20, int(total * .04)) + (2 << 20)
            scratch_per_row = (4 if indexed else 2) * row_bytes
            minimum = reserve + floor * scratch_per_row
            output = allocate_with_recovery(
                lambda: x.new_empty((stop-start, x.shape[-1])), x.device, local,
                required_bytes=(stop-start) * row_bytes + minimum, reason='final-window-output')
            free = torch.cuda.mem_get_info(x.device)[0]
            if free < minimum:
                reclaimed = request_cuda_headroom(
                    x.device, local, reason='final-window-scratch',
                    required_free_bytes=reserve + min(1024, size) * scratch_per_row,
                    minimum_reclaimable_mib=0, allow_vbar_release=True)
                free = reclaimed['after']['free_bytes']
            size = max(floor, min(size, (free - reserve) // scratch_per_row))
        left = start
        while left < stop:
            right = min(left + size, stop)
            # Keep short tails on the same >=16-row RMSNorm reduction.
            # A repeated prefix is read only. Each output row commits once.
            read = max(start, min(left, right - floor))
            local_row = row[read-start:right-start] if indexed else row
            try:
                part = original(x, shift, scale, (read, right, local_row))
            except torch.cuda.OutOfMemoryError:
                if capturing or right - left <= floor:
                    raise
                size = max(floor, (right-left) // 2)
                continue
            output[left-start:right-start].copy_(part[left-read:])
            del part
            left = right
        return output

    model.add_object_patch(key, types.MethodType(modulate, layer))


def valid_segments(segments, tokens):
    cursor = 0
    for start, stop, row in segments:
        if start != cursor or not start <= stop <= tokens:
            return False
        if torch.is_tensor(row) and row.ndim and (row.ndim != 1 or row.numel() != stop - start):
            return False
        cursor = stop
    return cursor == tokens


def local_segments(segments, start, stop):
    result = []
    for a, b, row in segments:
        left, right = max(a, start), min(b, stop)
        if left >= right:
            continue
        if torch.is_tensor(row) and row.ndim:
            row = row[left-a:right-a]
        result.append((left-start, right-start, row))
    return result


def window_rows(chunk_rows, row_bytes, *, alignment=1, cap=None):
    """One row geometry for admission, weight reuse and execution."""
    window = max(1, WINDOW_BYTES // (row_bytes * chunk_rows)) * chunk_rows
    unit = alignment if 1 < alignment <= window else chunk_rows
    if cap is not None:
        window = min(window, cap)
    return max(1, window // unit) * unit


class WindowBudget:
    """Bound extra live activations. The root residual is already allocated."""
    def __init__(self, available, hidden, up, *, keep_swiglu, indexed):
        self.available = max(0, int(available))
        self.initial_available = self.available
        self.row = hidden * 4
        # A prepared FP8 pair keeps its half-width FP16 scratch even across
        # norm and commit. Use the eager fallback high-water mark as well.
        self.scratch = (up // 2) * 2 if keep_swiglu else 0
        self.project = 2 * hidden + max(4 * up, up + 6 * hidden)
        # Norm output + temporary, or normalized output + commit clone.
        # Indexed modulation can additionally materialize a gathered table.
        self.outer = self.row * (3 if indexed else 2) + 8
        self.slack = 2 << 20

    def tile_limit(self):
        # At least one full tile must fit in the residual window.
        per_row = self.scratch + max(self.outer, self.row + self.project)
        return max(0, self.available - self.slack) // per_row

    def row_limit(self, tile):
        # Norm and GEMM do not peak at the same time. A smaller or frozen
        # tile can pack more rows, so solve again for the actual tile size.
        usable = self.available - self.slack - tile * self.scratch
        return max(0, min(usable // self.outer, (usable - tile * self.project) // self.row))

    def peak(self, rows, tile):
        return (self.slack + tile * self.scratch
                + max(rows * self.outer, rows * self.row + tile * self.project))


class ResidualWindows:
    def __init__(self, block, shift, scale, gate, segments, *, progressive=False):
        self.norm = block.norm2
        self.shift, self.scale, self.gate = shift, scale, gate
        self.segments = segments
        self.cursor = 0
        self.progressive = progressive
        self.window_cap = None
        self.active_rows = None
        self.budget = None
        self.committing = False

    def planned_rows(self, chunk_rows, row_alignment=1, tile_rows=None, *, row_bytes=None):
        cap = self.window_cap
        if self.budget is not None:
            affordable = self.budget.row_limit(tile_rows or chunk_rows)
            cap = affordable if cap is None else min(cap, affordable)
        if row_bytes is None:
            row_bytes = self.budget.row if self.budget is not None else self.gate.shape[-1] * 4
        return window_rows(chunk_rows, row_bytes, alignment=row_alignment, cap=cap)

    def _stage(self, rows, segments, project, ops):
        # This frame owns every disposable tensor. No retry may straddle
        # the copy into the live residual, including the fused FC2 path.
        from comfy.ldm.minimax.model import _mod_gate, _mod_scale_shift
        h = self.norm(rows)
        if ops is not None:
            if (h.dtype != torch.float32 or not h.is_contiguous()
                    or h.shape != rows.shape or h.data_ptr() == rows.data_ptr()):
                raise io_native.RetryWindow
            if not io_native.ENABLE_MOD_HALF:
                h = _mod_scale_shift(h, self.shift, self.scale, segments)
            project(h, io_native.Window(ops, self, rows, segments))
            return h
        h = _mod_scale_shift(h, self.shift, self.scale, segments)
        projected = project(h)
        return _mod_gate(rows.clone(), self.gate, projected, segments)

    def apply(self, x, chunk_rows, project, *, try_fusion=False, row_alignment=1, tile_rows=None):
        ops = io_native.mlp_ops(self, x) if try_fusion else None
        window = self.planned_rows(chunk_rows, row_alignment, tile_rows,
                                   row_bytes=x.shape[1] * x.element_size())
        unit = row_alignment if row_alignment > 1 else chunk_rows
        while self.cursor < len(x):
            self.active_rows = window
            stop = min(len(x), self.cursor + window)
            rows = x[self.cursor:stop]
            segments = local_segments(self.segments, self.cursor, stop)
            try:
                updated = self._stage(rows, segments, project, ops)
            except io_native.RetryWindow:
                if ops is None:
                    raise
                ops = None
                continue
            except torch.cuda.OutOfMemoryError as exc:
                if not self.progressive or len(rows) <= unit:
                    raise
                # Release the failed stage's disposable buffers before
                # measuring the margin for another attempt.
                import traceback
                traceback.clear_frames(exc.__traceback__)
                free, total = torch.cuda.mem_get_info(x.device)
                if free <= max(512 << 20, int(total * .04)):
                    # Even a one-row norm cannot pass. Let the caller
                    # release prepared weights rather than retrying in place.
                    raise
                window = max(1, len(rows) // (2 * unit)) * unit
                self.window_cap = window
                from .fp8_pages import ACTIVE
                session = ACTIVE.get()
                if session is not None:
                    session.stats['residual_window_reductions'] += 1
                continue
            self.committing = True
            rows.copy_(updated)
            self.cursor = stop
            self.committing = False
            del updated
        return x


def finish(block, x, shift, scale, gate, segments, options):
    from comfy.ldm.minimax.model import _mod_gate, _mod_scale_shift
    from ..core.tokenwise_chunking import PATCH_MARKER
    mlp = block.mlp
    profile = weight_profile_from_options(options)
    large = (fp8_windows(x, options)
             or (profile in grouped_mlp.GROUPED and x.ndim == 2
                 and len(x) >= grouped_mlp.MIN_WINDOW_ROWS))
    if (ENABLED and x.is_cuda and x.ndim == 2 and x.dtype == torch.float32
            and not torch.is_grad_enabled() and x.is_contiguous()
            and large
            and getattr(mlp.forward, PATCH_MARKER, False)
            and not mlp._forward_hooks and not mlp._forward_pre_hooks
            and not block.norm2._forward_hooks and not block.norm2._forward_pre_hooks
            and mlp.fc2.out_features == x.shape[1]
            and valid_segments(segments, len(x))):
        plan = ResidualWindows(block, shift, scale, gate, segments,
                               progressive=profile in WINDOWED_VIDEO_PROFILES and len(x) >= 65536)
        return mlp(x, residual_windows=plan)
    h = _mod_scale_shift(block.norm2(x), shift, scale, segments)
    return _mod_gate(x, gate, mlp(h), segments)
