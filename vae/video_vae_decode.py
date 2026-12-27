"""Per-output preview tiling for the original MiniMax H3 video decoder."""
from copy import copy


class H3V100VideoVAEDecode:
    DEPRECATED = True
    CATEGORY = "MiniMax H3/V100"
    FUNCTION = "decode"
    RETURN_TYPES = ("IMAGE",)
    DESCRIPTION = "Decode video frames. Preview reduces spatial tile overlap on the original H3 FP16 video VAE."

    @classmethod
    def INPUT_TYPES(cls):
        from nodes import VAEDecode

        inputs = dict(VAEDecode.INPUT_TYPES()["required"])
        inputs["mode"] = (["Final", "Preview"], {"default": "Final"})
        return {"required": inputs}

    def decode(self, vae, samples, mode="Final"):
        from nodes import VAEDecode

        if mode == "Preview":
            vae = _preview_vae(vae)
        return VAEDecode().decode(vae, samples)


def _supports_video_tiles(vae):
    import torch

    model = getattr(vae, "first_stage_model", None)
    if (type(model).__module__ != "comfy.ldm.minimax.vae"
            or type(model).__name__ != "MiniMaxH3VideoVAE"
            or getattr(vae, "vae_dtype", None) != torch.float16
            or getattr(model, "noncausal", True)
            or not getattr(model, "tiling", False)
            or getattr(model, "tile_size", None) != 256
            or getattr(model, "tile_overlap_min", None) != 64):
        return False
    return True


def _preview_vae(vae):
    if not _supports_video_tiles(vae):
        return vae
    model = vae.first_stage_model

    # Keep the model patcher, weight dictionaries and buffers shared. Only the
    # geometric setting belongs to this decode, including any native tiled retry.
    preview = copy(vae)
    preview.first_stage_model = copy(model)
    preview.first_stage_model.tile_overlap_min = 32
    return preview
