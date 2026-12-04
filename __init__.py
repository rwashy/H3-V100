"""MiniMax H3 V100 optimization node."""
from .h3_optimize import H3V100Optimize
from .image_reference_cache import install as _install_image_reference_cache

_install_image_reference_cache()
__version__ = "2.1.0-rc1"
WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {"H3V100Optimize": H3V100Optimize}
NODE_DISPLAY_NAME_MAPPINGS = {"H3V100Optimize": "H3 V100 Optimize"}
