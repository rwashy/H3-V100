"""SM70 six-bit ConvRot LoRA writeback. Reproduce the Comfy grid and seed."""
from pathlib import Path

import numpy as np
import torch
from . import grouped_refine


class VideoRepack:
    def __init__(self, cupy):
        from comfy_kitchen.backends.eager import w4a8_int8 as eager

        if eager._ALS_ITERS != 2 or eager._W6_LEVELS != 31:
            raise ValueError('Unsupported W6 scale refinement')
        self.budget = eager._QUANT_ROW_ELEM_BUDGET
        self.rotate = eager.rotate_int8_convrot_weight
        self.cupy = cupy
        source = Path(__file__).with_suffix('.cu').read_text(encoding='utf8')
        self.kernel = cupy.RawKernel(source, 'pack_six', options=('--std=c++14', '--fmad=false'))
        self.kernel.compile()
        self.refine = None

    def check_compatibility(self, device):
        try:
            self.refine = grouped_refine.build(self.cupy, 6)
            self._check(device)
        except Exception:
            # The installed reduction order or compiler can differ. Keep
            # Comfy reductions while still fusing the grid search and packing.
            self.refine = None
            self._check(device)

    def _check(self, device):
        from comfy_kitchen.backends.eager.w4a8_int8 import quantize_w4a8_int8_weight

        generator = torch.Generator(device=device).manual_seed(71471)
        for dtype in (torch.float16, torch.float32):
            test = torch.randn((64, 512), device=device, generator=generator).to(dtype)
            test[0].zero_()
            test[1, 256:] *= 0.00001
            expected = quantize_w4a8_int8_weight(
                test, group_size=32, convrot_groupsize=256, symmetric=True, codebook=False,
                bits=6, stochastic_rounding=17, scale_dtype=torch.float8_e4m3fn, scale_search=False)
            actual = self.encode(test, 17)
            for reference, found in zip(expected, actual, strict=True):
                if reference is None and found is None:
                    continue
                if (reference is None or found is None or reference.dtype != found.dtype
                        or reference.shape != found.shape
                        or not torch.equal(reference.view(torch.uint8), found.view(torch.uint8))):
                    raise ValueError('Comfy W6 code or scale mismatch')

    def encode(self, weight, seed):
        rows, width = weight.shape
        block_rows = max(1, self.budget // width)
        device = weight.device
        packed = torch.empty((rows, width * 3 // 4), dtype=torch.int8, device=device)
        relative = torch.empty((rows, width // 32), dtype=torch.float8_e4m3fn, device=device)
        channels = torch.empty(rows, dtype=torch.float32, device=device)
        cupy = self.cupy
        stream = torch.cuda.current_stream(device)
        with cupy.cuda.Device(device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
            for start in range(0, rows, block_rows):
                end = min(start + block_rows, rows)
                rotated = self.rotate(weight[start:end].contiguous(), 256).float().view(end - start, -1, 32)
                if self.refine is not None:
                    scale, channel = grouped_refine.run(self.refine, rotated)
                else:
                    scale = (rotated.abs().amax(-1, keepdim=True) / 31.).clamp_(min=1e-8)
                    for iteration in range(3):
                        selected = (rotated / scale).round_().clamp_(-31., 31.)
                        if iteration < 2:
                            numerator = (rotated * selected).sum(-1, keepdim=True)
                            denominator = (selected * selected).sum(-1, keepdim=True).clamp_(min=1e-8)
                            scale = (numerator / denominator).clamp_(min=1e-8)
                            del numerator, denominator, selected
                    channel = ((selected * scale).abs().amax((1, 2)) / 127.).clamp_(min=1e-8)
                    del selected
                channels[start:end].copy_(channel)
                rel = relative[start:end]
                rel.copy_(scale.squeeze(-1) / channel.unsqueeze(1))
                step = rel.float()
                # Use Comfy's original row chunks, Philox draw shape and seed offsets.
                # The CUDA search rounds just the visited grid values per group.
                generator = torch.Generator(device=device).manual_seed(int(seed) + start)
                noise = torch.rand((rotated.numel() // 32, 32), device=device, dtype=torch.float32,
                                   generator=generator)
                count = rotated.numel() // 4
                tensors = (rotated, step, channel, noise, packed[start:end])
                args = tuple(np.uint64(t.data_ptr()) for t in tensors) + (np.int32(width), np.int32(count))
                self.kernel(((count + 255) // 256,), (256,), args)
                del tensors, rotated, step, channel, noise, scale
        return packed, relative, channels, None, None
