"""SM70 W4 image attention readout. Native rotation, quantization and integer GEMM."""
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


in_projection = ContextVar("h3_image_w4_in_projection", default=False)
SUPPORTED_ARGUMENTS = frozenset(("x","qdata","s_rel","s_channel","codebook","correction","bias",
                                 "group_size","convrot_groupsize","out_dtype","input_act","input_act_weight",
                                 "input_act_eps","residual","residual_scale"))


@lru_cache(maxsize=8)
def kernels(device):
    try:
        import cupy
        from comfy_kitchen.backends.eager import quantization as quant
        for name in ("_build_hadamard", "_rotate_activation", "quantize_int8_rowwise", "_int8_matmul_accumulate"):
            getattr(quant, name)
        source = Path(__file__).with_name("image_w4_output.cu").read_text(encoding="ascii")
        with cupy.cuda.Device(device.index):
            unpack = cupy.RawKernel(source, "unpack_t")
            scale = cupy.RawKernel(source, "epilogue")
            unpack.compile()
            scale.compile()
        return unpack, scale
    except Exception:
        return None


def eligible(args):
    from comfy_kitchen.constraints import ValidationResult
    from .image_w4_decode import _active
    resources = _active.get()
    x = args.get("x")
    if not in_projection.get() or resources is None or torch.is_grad_enabled():
        return ValidationResult.fail("x", "outside image inference readout")
    if (not SUPPORTED_ARGUMENTS.issuperset(args)
            or not isinstance(x, torch.Tensor) or x.device != resources.device or x.dtype != torch.float32
            or x.ndim != 2 or x.shape[1] != 7168 or not 0 < x.shape[0] <= (2**31-1)//7168
            or args.get("out_dtype") != torch.float32 or args.get("group_size") != 16
            or args.get("convrot_groupsize") != 256 or any(args.get(name) is not None for name in
            ("bias", "correction", "input_act", "input_act_weight", "residual", "residual_scale"))):
        return ValidationResult.fail("x", "unsupported W4 output options")
    for name, dtype, shape in (("qdata",torch.int8,(5376,3584)), ("s_rel",torch.float8_e4m3fn,(5376,448)),
                               ("s_channel",torch.float32,(5376,)), ("codebook",torch.float32,(16,))):
        tensor = args.get(name)
        if (not isinstance(tensor,torch.Tensor) or tensor.device != x.device or tensor.dtype != dtype
                or tensor.shape != shape or not tensor.is_contiguous()):
            return ValidationResult.fail(name, "unsupported W4 output tensor")
    if kernels(x.device) is None:
        return ValidationResult.fail("x", "CUDA kernel unavailable")
    return ValidationResult.ok()


def project(x, qdata, s_rel, s_channel, codebook):
    from comfy_kitchen.backends.eager import quantization as quant
    from .image_w4_decode import _active
    resources = _active.get()
    n, packed = qdata.shape
    k = packed * 2
    unpack, scale = kernels(x.device)
    def pointers(*tensors):
        return tuple(np.uint64(tensor.data_ptr()) for tensor in tensors)
    with resources.cupy.cuda.Device(x.device.index), resources.cupy.cuda.ExternalStream(torch.cuda.current_stream(x.device).cuda_stream):
        rhs = torch.empty((k,n), device=x.device, dtype=torch.int8)
        unpack(((k+31)//32,(n+31)//32),(32,8),
               pointers(qdata,s_rel,codebook,resources.table,rhs)+(np.int32(n),np.int32(k)))
        rotation = quant._build_hadamard(256, device=x.device, dtype=x.dtype)
        activation, row_scale = quant.quantize_int8_rowwise(quant._rotate_activation(x,rotation,256))
        accumulator = quant._int8_matmul_accumulate(activation,rhs)
        del activation, rhs
        output = x.new_empty((x.shape[0],n))
        scale(((output.numel()+255)//256,),(256,),
              pointers(accumulator,row_scale,s_channel,output)+(np.int32(output.numel()),np.int32(n),np.int32(accumulator.stride(0))))
        return output


def w4a8_int8_linear(**args):
    try:
        return project(*(args[name] for name in ("x","qdata","s_rel","s_channel","codebook")))
    except torch.cuda.OutOfMemoryError:
        pass
    # Leave the exception scope so the failed projection's temporaries can be released.
    from comfy_kitchen.backends.eager.w4a8_int8 import w4a8_int8_linear as original
    return original(**args)
