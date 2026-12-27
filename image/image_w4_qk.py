"""Use the FP32 SM70 RMSNorm/RoPE operation without whole-image FP32 Q/K tensors."""
import torch

from ..native import io_native
from ..quantization.grouped_mlp import MIN_WINDOW_ROWS
from ..quantization.weight_profile import W4A8_IMAGE_PROFILE, weight_profile_from_options

OPTION = 'v100_h3_w4_qk'


def prepare(attention, q, k, v, rope, options):
    if (weight_profile_from_options(options) != W4A8_IMAGE_PROFILE
            or not options.get('v100_h3_image_no_audio')
            or torch.is_grad_enabled() or not io_native.ENABLE_QK_INPLACE
            or q.ndim != 2 or q.size(0) < 1024 or q.size(1) != 7168
            or not options.get(OPTION, q.size(0) >= MIN_WINDOW_ROWS)
            or attention.head_dim != 128 or attention.heads != 56
            or q.dtype != torch.float16 or not q.is_cuda
            or any(t.device != q.device or t.shape != q.shape or t.dtype != q.dtype for t in (k,v))
            or not isinstance(rope, torch.Tensor) or rope.dtype != torch.float32
            or rope.device != q.device or not rope.is_contiguous()
            or rope.ndim != 6 or rope.shape[:3] != (1,len(q),1) or not 0 < rope.size(3) <= 64
            or rope.shape[-2:] != (2,2)):
        return None
    ops = io_native.qk_ops(q.device)
    if ops is None:
        return None
    import comfy.model_management as management
    try:
        qw = management.cast_to(attention.q_norm.weight, dtype=torch.float32, device=q.device)
        kw = management.cast_to(attention.k_norm.weight, dtype=torch.float32, device=q.device)
        if options.get('_h3_w4_ref_slice') is not None:
            from . import image_compact
            if image_compact.ENABLED:
                packed = image_compact.compact(q,k,v,rope,qw,kw,float(attention.q_norm.eps),options['_h3_w4_ref_slice'])
                if packed is not None:
                    return packed
        # A standard combined projection uses strided splits. Keep its GEMM shape
        # and allocate only the three contiguous FP16 buffers needed by Flash.
        # Write only to fresh Q/K storage, never into another node's tensors.
        shape = (len(q), attention.heads, attention.head_dim)
        qc = q.clone(memory_format=torch.contiguous_format).view(shape)
        kc = k.clone(memory_format=torch.contiguous_format).view(shape)
        vc = v.contiguous().view(shape)
        if ops.qk_inplace(qc, kc, rope, qw, kw, float(attention.q_norm.eps)):
            return qc, kc, vc
    except torch.cuda.OutOfMemoryError:
        pass
    return None
