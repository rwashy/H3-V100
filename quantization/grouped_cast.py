"""Keep the original compressed base in Comfy and apply LoRA after a dense cast.

Only a sampler-local clone changes the representation of supported patches.
Comfy owns loading, eviction, stream synchronization and adapter execution.
"""
import torch

from .weight_profile import INT8_CONVROT_PROFILE, WEIGHT_PROFILE_OPTION_KEY, W6A8_PROFILE, _projection_modules, weight_profile_from_options

OPTION = 'v100_h3_grouped_postcast'
DEFAULT = True


class Merge:
    def __init__(self, key, entries):
        from comfy.model_patcher import LowVramPatch
        self.patch = LowVramPatch(key, {key: tuple(entries)})

    def __call__(self, dense):
        # Comfy calls registered weight functions on a fresh dense tensor.
        # Never patch the original source or a compressed resident page.
        if getattr(dense, '_qdata', None) is not None or dense.dtype not in (torch.float16, torch.float32):
            raise RuntimeError('The Comfy weight wrapper did not receive a dense projection')
        from . import int8_io, video_int8_decode
        if video_int8_decode.active() and int8_io.merge(self.patch, dense):
            return dense
        return self.patch(dense)


def compatible_functions(linear):
    chain = getattr(linear, 'weight_function', None)
    if not chain:
        return True
    return (isinstance(chain, (tuple, list)) and len(chain) == 1
            and type(chain[0]) is Merge and getattr(linear, 'weight_lowvram_function', None) is None)


def _local_model(patcher, options):
    from .grouped_lora import OPTION as LORA_ENABLED
    int8 = options.get(WEIGHT_PROFILE_OPTION_KEY) == INT8_CONVROT_PROFILE
    if ((not int8 and weight_profile_from_options(options) != W6A8_PROFILE) or not options.get(OPTION, DEFAULT)
            or not options.get(LORA_ENABLED, True) or options.get('prefetch_dynamic_vbars')
            or not getattr(patcher, 'patches', None) or torch.is_grad_enabled()
            or getattr(patcher, 'forced_hooks', None) or getattr(patcher, 'current_hooks', None)
            or getattr(patcher, 'hook_patches', None) or not callable(getattr(patcher, 'add_weight_wrapper', None))
            or torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks):
        return None
    try:
        from comfy.model_patcher import ModelPatcherDynamic
        from comfy.weight_adapter.lora import LoRAAdapter
        from comfy.ops import resolve_cast_module_with_vbar
    except ImportError:
        return None
    if type(patcher) is not ModelPatcherDynamic or not patcher.is_dynamic():
        return None
    from .lora_precision import _ordinary_entries
    if int8:
        from .video_int8_decode import compatible_model
    else:
        from .video_w6_decode import compatible_model
    diffusion = patcher.get_model_object('diffusion_model')
    if not compatible_model(diffusion):
        return None
    selected = {}
    for index, owner, name, module in _projection_modules(diffusion):
        path = f'diffusion_model.blocks.{index}.{owner}.{name}.'
        key = path + 'weight'
        entries = patcher.patches.get(key)
        if (not entries or patcher.weight_wrapper_patches.get(key)
                or patcher.object_patches.get(path + 'comfy_force_cast_weights') is not True
                or key in patcher.object_patches or path + 'forward' in patcher.object_patches
                or getattr(module, 'bias', None) is not None or getattr(module, 'pre_quant_scale', None) is not None
                or getattr(module, '_combined_linear', None) is not None
                or getattr(module, 'quant_format', None) != ('int8_tensorwise' if int8 else 'w6a8_int8')
                or getattr(module, '_forward_hooks', None) or getattr(module, '_forward_pre_hooks', None)
                or 'forward' in vars(module) or not hasattr(module, '_forward')
                or module.weight.dtype != torch.float32 or module.weight.device.type != 'cpu'
                or not _ordinary_entries(entries, module.weight, LoRAAdapter)):
            continue
        selected[key] = entries
    if not selected:
        return None
    local = patcher.clone()
    if (local.patches is patcher.patches or local.weight_wrapper_patches is patcher.weight_wrapper_patches
            or local.patches_uuid != patcher.patches_uuid):
        return None
    for key, entries in selected.items():
        if local.weight_wrapper_patches.get(key) or key not in local.patches:
            return None
        # The clone retains the same layer stack and ordinary control hooks.
        # add_weight_wrapper issues a new Comfy patch identity for the base pages.
        del local.patches[key]
        local.add_weight_wrapper(key, Merge(key, entries))
    return local


def sample(executor, *args, **kwargs):
    guider = getattr(executor, 'class_obj', None)
    original = getattr(guider, 'model_patcher', None)
    opts = getattr(guider, 'model_options', {}).get('transformer_options', {})
    local = _local_model(original, opts)
    if local is None:
        return executor(*args, **kwargs)
    guider.model_patcher = local
    try:
        return executor(*args, **kwargs)
    finally:
        guider.model_patcher = original
