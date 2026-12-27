"""Decode-only VAE branch for the original tiled H3 video VAE on Volta."""
from copy import copy
from functools import lru_cache
import logging
from pathlib import Path

import numpy as np
import torch

from .video_vae_decode import _supports_video_tiles
from .video_vae_devices import ClipScheduler

LOG = logging.getLogger(__name__)


@lru_cache(maxsize=8)
def _kernel_for(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (7, 0):
        return None
    try:
        import cupy
        source = Path(__file__).with_name("video_vae_rope.cu").read_text(encoding="utf-8")
        with cupy.cuda.Device(device.index):
            kernel = cupy.RawKernel(source, "norm_rotate_qk", options=("--std=c++14",))
            kernel.compile()
        return cupy, kernel
    except Exception as exc:
        LOG.warning("H3 video VAE fusion unavailable on %s, using native RMSNorm/RoPE: %s", device, type(exc).__name__)
        return None


def _branch_module(module):
    # Replacing children must only change this branch. The patcher continues
    # to own the original parameters, buffers and leaf projection modules.
    branch = copy(module)
    branch._modules = module._modules.copy()
    return branch


def _rotator(attention, backend, device):
    cupy, kernel = backend
    native = attention.rms_rope

    def rotate(q, k, table):
        if (torch.is_grad_enabled() or q.device != device or k.device != device or table.device != device
                or q.dtype != torch.float16 or k.dtype != q.dtype or table.dtype != q.dtype
                or q.ndim != 4 or q.shape != k.shape or q.shape[-1] != 64 or table.ndim != 6):
            return native(q, k, table)
        batch, tokens, heads, dim = q.shape
        pairs = table.shape[-3]
        # Comfy splits a packed contiguous [B, T, H, 3*64] into three views.
        # The kernel writes the first two lanes in place and uses 32-bit offsets.
        strides = (tokens * heads * 3 * dim, heads * 3 * dim, 3 * dim, 1)
        if (not 0 < q.numel() * 3 < 2**31 or q.stride() != strides or k.stride() != strides
                or k.data_ptr() != q.data_ptr() + dim * q.element_size()
                or not 0 < pairs <= 32 or table.shape != (batch, tokens, 1, pairs, 2, 2)
                or not table.is_contiguous() or table.numel() >= 2**31):
            return native(q, k, table)
        pointers = (q.data_ptr(), k.data_ptr(), table.data_ptr())
        sizes = (tokens, heads, pairs, batch, *strides[:3], *table.stride()[:2])
        args = tuple(map(np.uint64, pointers)) + tuple(map(np.int32, sizes)) + (np.float32(attention.norm_q.eps),)
        stream = torch.cuda.current_stream(device).cuda_stream
        with cupy.cuda.Device(device.index), cupy.cuda.ExternalStream(stream):
            kernel(((2 * batch * tokens * heads + 7) // 8,), (256,), args)
        return q, k
    return rotate


def _fused_decoder(decoder, device, backend):
    if backend is None or type(decoder).__name__ != "ViT3DDecoder":
        return decoder
    blocks = decoder.transformer_blocks
    branch = _branch_module(decoder)
    branch.transformer_blocks = _branch_module(blocks)
    for index, block in enumerate(blocks):
        attn = block.attn
        scale = getattr(attn, "qk_norm_scale", None)
        if (not callable(getattr(attn, "rms_rope", None)) or attn.dim_head != 64
                or not isinstance(scale, torch.Tensor) or scale.shape != (64,)
                or scale.is_meta or not torch.all(scale == 1).item()
                or type(attn.to_qkv.weight) not in (torch.Tensor, torch.nn.Parameter)
                or attn.to_qkv.weight.dtype != torch.float16):
            return decoder
        local = _branch_module(block)
        local.attn = _branch_module(attn)
        local.attn.rms_rope = _rotator(attn, backend, device)
        branch.transformer_blocks[index] = local
    return branch


class _DecodeBranch:
    def __init__(self, source, mode, gpu_mode, decoder_vae):
        self.source = source
        self.mode = mode
        self.gpu_mode = gpu_mode
        self.decode = decoder_vae.decode
        self.decode_tiled = decoder_vae.decode_tiled

    def __getattr__(self, name):
        return getattr(self.source, name)


class H3V100VideoVAEOptimize:
    CATEGORY = "MiniMax H3/V100"
    FUNCTION = "optimize"
    RETURN_TYPES = ("VAE",)
    DESCRIPTION = "Connect between the video VAE loader and VAE Decode. Bypass for native decoding."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",), "mode": (["Final", "Preview"], {"default": "Final"})},
                "optional": {"gpu_mode": (["Auto", "Single", "Dual"], {"default": "Auto",
                    "tooltip": "Auto splits larger temporal decodes. Dual also tries smaller multi-clip jobs. Single uses the VAE device."})}}

    def optimize(self, vae, mode="Final", gpu_mode="Auto"):
        if isinstance(vae, _DecodeBranch):
            if vae.mode == mode and vae.gpu_mode == gpu_mode:
                return (vae,)
            vae = vae.source
        if not _supports_video_tiles(vae):
            return (vae,)
        device = torch.device(vae.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        model = vae.first_stage_model
        decoder = _fused_decoder(model.decoder, device, _kernel_for(device))
        if decoder is model.decoder and mode != "Preview":
            return (vae,)
        local = copy(vae)
        local.first_stage_model = _branch_module(model)
        local.first_stage_model.decoder = decoder
        if mode == "Preview":
            local.first_stage_model.tile_overlap_min = 32
        if gpu_mode != "Single" and decoder is not model.decoder and torch.cuda.device_count() >= 2:
            overlap = local.first_stage_model.tile_overlap_min
            def fuse_peer(peer, device):
                fused = _fused_decoder(peer.decoder, device, _kernel_for(device))
                if fused is peer.decoder:
                    return None
                view = _branch_module(peer)
                view.decoder = fused
                view.tile_overlap_min = overlap
                return view
            scheduler = ClipScheduler(vae, local.first_stage_model, gpu_mode, fuse_peer)
            local.first_stage_model.decode_temporal = scheduler.decode
        return (_DecodeBranch(vae, mode, gpu_mode, local),)
