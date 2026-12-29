"""Per-call reuse choices for H3 grouped ConvRot weights. No cross-layer caches."""
from contextlib import ExitStack, contextmanager

import torch

from ..memory.cast_failure_cleanup import owned_casts
from .grouped_cast import compatible_functions
from ..memory.native_dynamic_vbar import CONTROLLER_KEY
from .weight_profile import INT8_CONVROT_PROFILE, W4A8_IMAGE_PROFILE, W6A8_PROFILE, weight_profile_from_options

MIB = 1024 ** 2
GROUPED = (W6A8_PROFILE, W4A8_IMAGE_PROFILE, INT8_CONVROT_PROFILE)
# Only window sequences exceeding the native short-call cap. Otherwise the
# existing compact-full fallback and its pressure history remain authoritative.
MIN_WINDOW_ROWS = 8449


def supports(mlp, profile):
    expected = 'w6a8_int8' if profile == W6A8_PROFILE else 'asym_w4a8_int8'
    if profile == INT8_CONVROT_PROFILE:
        expected = 'int8_tensorwise'
    for layer in (mlp.fc1, mlp.fc2):
        if (getattr(layer, 'quant_format', None) != expected
                or not getattr(layer, 'comfy_force_cast_weights', False)
                or not hasattr(layer, '_forward') or 'forward' in vars(layer)
                or getattr(layer, 'bias', None) is not None
                or getattr(layer, 'pre_quant_scale', None) is not None
                or getattr(layer, '_combined_linear', None) is not None
                or layer._forward_hooks or layer._forward_pre_hooks
                or not compatible_functions(layer) or getattr(layer, 'bias_function', None)):
            return False
    return not (torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks)


def target(mlp, profile):
    count = sum(int(layer.in_features) * int(layer.out_features) for layer in (mlp.fc1, mlp.fc2))
    if profile == INT8_CONVROT_PROFILE:
        from .video_int8_decode import active
        # Dense pair + source + bounded rotation + LoRA/allocator allowance.
        # Leave room for the full eager rotation if the scope was declined.
        return max(1024 * MIB, 3 * count + 352 * MIB) if active() else 2048 * MIB
    # Packed source, group scales, dense pair, 1024-row tile and driver margin.
    fraction = (25 if profile == W6A8_PROFILE else 18)  # bytes per 32 coefficients
    max_width = max(int(layer.in_features) for layer in (mlp.fc1, mlp.fc2))
    return ((count * (64 + fraction) // 32 + max_width * 2048 + MIB - 1) // MIB + 128) * MIB


def _graph_pair_fits(mlp, x, rows, windows):
    """Try pinning the pair before evicting anything from a live Comfy graph."""
    device = getattr(x, 'device', None)
    if (windows is None or device is None or device.type != 'cuda'
            or rows < 1 or len(x) < MIN_WINDOW_ROWS):
        return False
    from .fp8_residual import window_rows
    from ..memory.graph_capacity import active_primary_graph
    # Compare against the two full FP32 activation buffers which are no
    # longer live. These bytes are NOT credited as driver free memory.
    row_bytes = x.shape[1] * 4
    # Use the largest possible window here, before a weight pair has
    # actually been acquired. A subsequent pressure cap can only shrink it.
    window = window_rows(rows, row_bytes)
    saved = (2 * len(x) - min(len(x), window)) * row_bytes
    second = int(mlp.fc2.in_features) * int(mlp.fc2.out_features) * 2
    return saved >= second + 32 * MIB and active_primary_graph(device) is not None


def choose(mlp, x, options, snapshot, rows, windows):
    if torch.is_grad_enabled() or x.dtype != torch.float32 or x.shape[1] != 5376:
        return 'ordinary'
    profile = weight_profile_from_options(options)
    if not supports(mlp, profile):
        return 'ordinary'
    free = int(snapshot['free_bytes'])
    goal = target(mlp, profile)
    if profile == W4A8_IMAGE_PROFILE:
        from ..image.image_w4_decode import _active
        if _active.get() is None:
            return 'ordinary'
        # The 4096+short-tail case is usually caused by pressure: no extra
        # residency without at least the full budget. Never evict for W4.
        if windows is None:
            return 'pair' if free >= goal + 256 * MIB else 'ordinary'
        if free >= goal:
            return 'pair'
        # A compact replay with the same window may attempt the same pair
        # that this MLP just used in the reference capture. No free memory
        # credit or eviction. Allocation failure still takes the usual retry.
        proof=getattr(windows,'ref_pair',None)
        if (proof and proof[:2]==(id(mlp),x.device) and proof[2]>=MIN_WINDOW_ROWS
                and rows<len(x)<proof[2] and rows==proof[3]):
            from ..memory.graph_capacity import active_primary_graph
            if active_primary_graph(x.device) is not None:
                return 'pair'
        # Inside an active Comfy allocation graph, externally visible free
        # memory may be near zero even when both weights fit. With at least
        # two full chunks, avoiding normalized input + full output saves more
        # live storage than the second weight costs. Actually acquire and
        # pin the pair, and retry from the first uncommitted window on OOM.
        if _graph_pair_fits(mlp, x, rows, windows):
            return 'pair'
        if free >= 256 * MIB:
            return 'pair'
        if free >= 128 * MIB:
            return 'up'
        return 'ordinary'
    if profile == INT8_CONVROT_PROFILE:
        from .video_int8_decode import active
        if not active():
            return 'pair' if free >= goal else 'ordinary'
    else:
        from .video_w6_decode import active
    if not active():
        return 'pair' if free >= 1024 * MIB else 'ordinary'
    if free >= goal or _graph_pair_fits(mlp, x, rows, windows):
        return 'pair'
    # W6's two weights are used by *all* windows. Ask the existing VBAR
    # controller for one allocation budget, not per projection or per tile.
    from ..memory.runtime_memory import request_cuda_headroom
    if options.get(CONTROLLER_KEY) is not None:
        try:
            result = request_cuda_headroom(x.device, options, reason=('int8-mlp-pair' if profile == INT8_CONVROT_PROFILE else 'w6-mlp-pair'),
                                           required_free_bytes=goal, snapshot=snapshot,
                                           minimum_reclaimable_mib=0, allow_vbar_release=True)
            free = int(result['after']['free_bytes'])
        except torch.cuda.OutOfMemoryError:
            return 'ordinary'
    if free >= goal:
        return 'pair'
    if windows is not None and free >= 512 * MIB:
        return 'up'
    return 'ordinary'


@contextmanager
def prepare_up(mlp, x, options):
    from .lora_precision import prepare
    with owned_casts((mlp.fc1, mlp.fc2), x.device, options), ExitStack() as stack:
        w, b = prepare(stack, mlp.fc1, x.device, torch.float16, options)
        yield ((w, b, None, None), w.numel() * w.element_size())
