"""Model-scoped W4 projection decoding and LoRA writeback for H3 Image on SM70."""
from contextvars import ContextVar
from . import image_w4_output
from .image_w4_output import w4a8_int8_linear
from functools import lru_cache
import logging
from pathlib import Path
import sys

import numpy as np
import torch


LOGGER = logging.getLogger("H3ImageW4")
BACKEND = "h3_v100_image_w4"
OP = "dequantize_w4a8_int8_weight"
PACK_OP = "quantize_w4a8_int8_weight"
PACKED_SHAPES = {(21504, 2688), (28672, 2688), (5376, 7168)}
WRITEBACK_SHAPES = {(21504, 5376), (28672, 5376), (5376, 14336), (5376, 7168)}
_active = ContextVar("h3_image_w4_resources", default=None)


def _eligible(args):
    from comfy_kitchen.constraints import ValidationResult

    q = args["qdata"]
    resources = _active.get()
    if (resources is not None and isinstance(q, torch.Tensor) and q.device == resources.device
            and ((args['output_dtype'] == torch.float16 and tuple(q.shape) in PACKED_SHAPES)
                 or (args['output_dtype'] == torch.float32 and tuple(q.shape) == (5376, 3584)
                     and getattr(resources, 'float_kernel', None) is not None))):
        rows, packed_cols = q.shape
        expected = ((q, torch.int8, q.shape),
                    (args["s_rel"], torch.float8_e4m3fn, (rows, packed_cols // 8)),
                    (args["s_channel"], torch.float32, (rows,)),
                    (args["codebook"], torch.float32, (16,)))
        if (args["group_size"] == 16 and args["convrot_groupsize"] == 256
                and args["correction"] is None
                and all(t is not None and t.device == q.device and t.dtype == dtype
                        and t.shape == shape and t.is_contiguous() for t, dtype, shape in expected)):
            return ValidationResult.ok()
    return ValidationResult.fail("qdata", "outside supported H3 Image W4 projection layouts")


@lru_cache(maxsize=1)
def _registry():
    from comfy_kitchen.constraints import FunctionConstraints
    from comfy_kitchen.registry import registry

    registry.register(BACKEND, sys.modules[__name__], {
        OP: FunctionConstraints(call_rules=(_eligible,)),
        "w4a8_int8_linear": FunctionConstraints(call_rules=(image_w4_output.eligible,)),
        PACK_OP: FunctionConstraints(call_rules=(_eligible_pack,)),
    })
    return registry


@lru_cache(maxsize=8)
def _repacker(device):
    try:
        import cupy
        from .image_w4_repack import ImageRepack
        with cupy.cuda.Device(device.index):
            packer = ImageRepack(cupy)
            packer.check_compatibility(device)
        return packer
    except Exception as exc:
        LOGGER.warning("H3 Image W4 fast writeback unavailable on %s, using Comfy: %s", device, type(exc).__name__)
        return None


def _eligible_pack(args):
    from comfy_kitchen.constraints import ValidationResult

    weight = args.get("weight")
    book = args.get("codebook_tensor")
    resources = _active.get()
    if (resources is not None and isinstance(weight, torch.Tensor) and weight.device == resources.device
            and weight.dtype in (torch.float16, torch.float32) and weight.ndim == 2
            and tuple(weight.shape) in WRITEBACK_SHAPES
            and args.get("group_size") == 16 and args.get("convrot_groupsize") == 256
            and args.get("bits") == 4 and args.get("codebook") and args.get("symmetric")
            and args.get("scale_search") is False and args.get("scale_dtype") == torch.float8_e4m3fn
            and isinstance(args.get("stochastic_rounding"), int) and args["stochastic_rounding"] > 0
            and isinstance(book, torch.Tensor) and book.device == weight.device and book.dtype == torch.float32
            and book.shape == (16,) and book.is_contiguous() and _repacker(weight.device) is not None):
        return ValidationResult.ok()
    return ValidationResult.fail("weight", "outside validated H3 Image W4 LoRA writeback")


def quantize_w4a8_int8_weight(weight, codebook_tensor, stochastic_rounding, **kwargs):
    return _repacker(weight.device).encode(weight, codebook_tensor, stochastic_rounding)


class _Resources:
    def __init__(self, device):
        import cupy
        from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard

        self.device = device
        self.cupy = cupy
        with cupy.cuda.Device(device.index):
            source = Path(__file__).with_name("image_w4_decode.cu").read_text(encoding="utf-8")
            self.kernel = cupy.RawKernel(source, "decode_w4_half", options=("--std=c++14",))
            self.kernel.compile()
            self.table = torch.arange(256, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
            self.rotation = _build_hadamard(256, device=device, dtype=torch.float16).T
            self.float_kernel = None
            try:
                extra = cupy.RawKernel(source, "decode_w4_float", options=("--std=c++14",))
                extra.compile()
                self.float_rotation = _build_hadamard(256, device=device, dtype=torch.float32).T
                self.float_kernel = extra
            except Exception as error:
                LOGGER.warning('W4 FP32 expansion unavailable, using Comfy (%s)', type(error).__name__)
            from ..quantization import grouped_rotation
            grouped_rotation.setup(self, 4)
            self.ready = torch.cuda.Event()
            self.ready.record(torch.cuda.current_stream(device))


@lru_cache(maxsize=8)
def _setup(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (7, 0):
        return None
    try:
        resources = _Resources(device)
        return _registry(), resources
    except Exception as exc:
        # Optional CuPy/NVRTC and kitchen registration are probed before any model work.
        LOGGER.warning("H3 Image W4 fast decode unavailable on %s, using Comfy: %s", device, type(exc).__name__)
        return None


def image_decode_wrapper(executor, x, *args, **kwargs):
    setup = _setup(x.device)
    if setup is None:
        return executor(x, *args, **kwargs)
    registry, resources = setup
    if not registry.is_available(BACKEND) or getattr(registry._thread_local, "backend_override", None):
        return executor(x, *args, **kwargs)
    torch.cuda.current_stream(x.device).wait_event(resources.ready)
    token = _active.set(resources)
    try:
        with registry.use_backend(BACKEND):
            return executor(x, *args, **kwargs)
    finally:
        _active.reset(token)


def dequantize_w4a8_int8_weight(qdata, s_rel, s_channel, codebook, **kwargs):
    """Decode into a small tile and rotate it straight into the final dense weight."""
    resources = _active.get()
    cupy = resources.cupy
    rows, packed_cols = qdata.shape
    width = 2 * packed_cols
    dtype = kwargs['output_dtype']
    tile_rows = 512 if dtype == torch.float32 else 1024
    kernel = resources.float_kernel if dtype == torch.float32 else resources.kernel
    rotation = resources.float_rotation if dtype == torch.float32 else resources.rotation
    output = torch.empty((rows, width), device=qdata.device, dtype=dtype)
    if dtype == torch.float16:
        from ..quantization import grouped_rotation
        if grouped_rotation.run(resources, qdata, s_rel, s_channel, codebook, output):
            return output
    scratch = output.new_empty((tile_rows, width))
    stream = torch.cuda.current_stream(qdata.device)
    with cupy.cuda.Device(qdata.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
        for start in range(0, rows, tile_rows):
            length = min(rows - start, tile_rows)
            count = length * width
            pointers = (qdata.data_ptr() + start * packed_cols,
                        s_rel.data_ptr() + start * s_rel.stride(0),
                        s_channel.data_ptr() + start * s_channel.element_size(),
                        codebook.data_ptr(), resources.table.data_ptr(), scratch.data_ptr())
            kernel(((count + 255) // 256,), (256,), tuple(map(np.uint64, pointers))
                             + (np.int32(count), np.int32(width)))
            torch.mm(scratch[:length].view(-1, 256), rotation,
                     out=output[start:start + length].view(-1, 256))
    return output
