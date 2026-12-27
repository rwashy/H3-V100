"""ComfyUI registrations for the H3 model and video VAE optimizers."""
from .nodes.h3_optimize import H3V100Unified
from .vae.video_vae_optimize import H3V100VideoVAEOptimize
from .image.image_reference_cache import install as _install_image_reference_cache

_install_image_reference_cache()
WEB_DIRECTORY = "./web"
__version__ = "3.0.0"
NODE_CLASS_MAPPINGS = {
    "H3V100Unified": H3V100Unified,
    "H3V100VideoVAEOptimize": H3V100VideoVAEOptimize,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3V100Unified": "H3 V100 Optimize",
    "H3V100VideoVAEOptimize": "H3 V100 Video VAE Optimize",
}
