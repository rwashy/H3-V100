"""Re-quantize merged H3 Image weights with their original W4 codebook and seed."""
from pathlib import Path

import numpy as np
import torch


class ImageRepack:
    def __init__(self, cupy):
        from comfy_kitchen.backends.eager import w4a8_int8

        if w4a8_int8._ALS_ITERS != 2:
            raise ValueError("Unsupported kitchen group-scale refinement")
        self.budget = w4a8_int8._QUANT_ROW_ELEM_BUDGET
        self.rotate = w4a8_int8.rotate_int8_convrot_weight
        self.cupy = cupy
        module = cupy.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(encoding="utf-8"),
            options=("--std=c++14", "--fmad=false"),
        )
        self.nearest = module.get_function("nearest_levels")
        self.pack_pairs = module.get_function("pack_pairs")
        self.pack_warp = module.get_function("pack_four_warp")
        self.refine = None

    def check_compatibility(self, device):
        try:
            from ..quantization import grouped_refine
            self.refine = grouped_refine.build(self.cupy, 4)
            self._check(device)
        except Exception:
            self.pack_warp = None
            try:
                self._check(device)
            except Exception:
                self.refine = None
                self._check(device)

    def _check(self, device):
        from comfy_kitchen.backends.eager.w4a8_int8 import quantize_w4a8_int8_weight

        generator = torch.Generator(device=device).manual_seed(71471)
        book = torch.linspace(-1., 1., 16, device=device)
        for dtype in (torch.float16, torch.float32):
            weight = torch.randn((32, 512), device=device, generator=generator).to(dtype)
            expected = quantize_w4a8_int8_weight(
                weight, codebook_tensor=book, stochastic_rounding=17, scale_search=False,
            )
            actual = self.encode(weight, book, 17)
            for ref, got in zip(expected, actual, strict=True):
                if ref is None and got is None:
                    continue
                if (ref is None or got is None or ref.dtype != got.dtype or ref.shape != got.shape
                        or not torch.equal(ref.view(torch.uint8), got.view(torch.uint8))):
                    raise ValueError("Installed kitchen returned different W4 codes or scales")

    def encode(self, weight, book, seed):
        rows, width = weight.shape
        block_rows = max(1, self.budget // width)
        device = weight.device
        packed = torch.empty((rows, width // 2), dtype=torch.int8, device=device)
        relative = torch.empty((rows, width // 16), dtype=torch.float8_e4m3fn, device=device)
        channels = torch.empty(rows, dtype=torch.float32, device=device)
        cupy = self.cupy
        stream = torch.cuda.current_stream(device)
        with cupy.cuda.Device(device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
            for start in range(0, rows, block_rows):
                end = min(start + block_rows, rows)
                rotated = self.rotate(weight[start:end].contiguous(), 256).float().view(end - start, -1, 16)
                count = rotated.numel()
                if self.refine is not None:
                    from ..quantization import grouped_refine
                    scale, channel = grouped_refine.run(self.refine, rotated, book)
                else:
                    scale = rotated.abs().amax(-1, keepdim=True).clamp_(min=1e-8)
                    selected = torch.empty_like(rotated)
                    for iteration in range(3):
                        tensors = (rotated, scale, book, selected)
                        args = tuple(np.uint64(t.data_ptr()) for t in tensors) + (np.int32(count),)
                        self.nearest(((count + 255) // 256,), (256,), args)
                        if iteration < 2:
                            numerator = (rotated * selected).sum(-1, keepdim=True)
                            denominator = (selected * selected).sum(-1, keepdim=True).clamp_(min=1e-8)
                            scale = (numerator / denominator).clamp_(min=1e-8)
                            del numerator, denominator
                    channel = ((selected * scale).abs().amax((1, 2)) / 127.).clamp_(min=1e-8)
                channels[start:end].copy_(channel)
                rel = relative[start:end]
                rel.copy_(scale.squeeze(-1) / channel.unsqueeze(1))
                warp = self.pack_warp if count % 256 == 0 and width % 256 == 0 else None
                if warp is None:
                    levels = (book.view(1, 1, 16) * rel.float().unsqueeze(-1)).round_().clamp_(-127, 127)

                # Kitchen seeds each chunk separately and samples in the original element order.
                generator = torch.Generator(device=device).manual_seed(int(seed) + start)
                noise = torch.rand((count // 16, 16), dtype=torch.float32, device=device, generator=generator)
                if warp is not None:
                    tensors = (rotated, rel.float(), channel, noise, book, packed[start:end])
                    args = tuple(np.uint64(t.data_ptr()) for t in tensors) + (np.int32(width),)
                    warp((count // 256,), (256,), args)
                else:
                    pairs = count // 2
                    tensors = (rotated, levels, channel, noise, packed[start:end])
                    args = tuple(np.uint64(t.data_ptr()) for t in tensors) + (np.int32(width), np.int32(pairs))
                    self.pack_pairs(((pairs + 255) // 256,), (256,), args)
                    del levels
                del tensors, noise, rotated
        return packed, relative, channels, None, book
