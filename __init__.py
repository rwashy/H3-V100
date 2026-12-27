"""H3 V100 optimizer. SOL is internal to the MODEL node."""
from .h3_optimize import H3V100Unified
from .image_reference_cache import install as _install_image_reference_cache

_install_image_reference_cache()
WEB_DIRECTORY = "./web"
__version__ = "3.0.0"
NODE_CLASS_MAPPINGS = {"H3V100Unified": H3V100Unified}
NODE_DISPLAY_NAME_MAPPINGS = {"H3V100Unified": "H3 V100 Optimize"}
