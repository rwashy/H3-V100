"""Release inactive DynamicVRAM models at the H3 sampling phase boundary."""
import logging
import threading
from . import host_budget as budget
LOGGER = logging.getLogger('H3V100PhaseRelease')
MODEL_MARKER = '_h3_v100_phase_boundary_managed'
MODEL_ATTACHMENT = 'h3_v100_phase_boundary_managed'
LOAD_GUARD_MARKER = '_h3_v100_load_phase_guard'
LOAD_GUARD_ORIGINAL = '_h3_v100_load_phase_guard_original'
_install_lock = threading.Lock()
_managed_keys_lock = threading.Lock()
_managed_model_keys = set()
_PIN_SUBSETS = ('weights-fast', 'patches-fast', 'weights-loaded', 'patches-loaded', 'weights', 'patches')
_RETAINED = '_h3_v100_inactive_encoder'

def _subsets(state):
    # Older Comfy versions index each requested subset directly.
    return [k for k in _PIN_SUBSETS if k in state]

def _host_bytes(model):
    state = _dynamic_pin_state(model)
    return sum(int(state[k][0].size) for k in _subsets(state))

def _is_encoder(model):
    inner = getattr(model, 'model', None)
    return any(c.__module__ == 'comfy.text_encoders.minimax' and c.__name__ == 'MiniMaxH3TEModel'
               for c in type(inner).__mro__)

def _incoming(models):
    # Avoid counting a clone's existing backing store twice.
    seen = set()
    missing = 0
    try:
        for model in models:
            key = _model_key(model)
            if key in seen:
                continue
            seen.add(key)
            size = int(model.model_size())
            held = 0
            if getattr(model, 'load_device', None) in getattr(model.model, 'dynamic_pins', {}):
                held = _size_from(model, 'loaded_ram_size')
            if size <= 0:
                return None
            missing += max(0, size - held)
        return missing
    except Exception:
        return None


def _size_from(model, method_name):
    method = getattr(model, method_name, None)
    if not callable(method):
        return 0
    value = method()
    return 0 if value is None else max(0, int(value))

def _dynamic_pin_state(model):
    inner = getattr(model, 'model', None)
    states = getattr(inner, 'dynamic_pins', None)
    device = getattr(model, 'load_device', None)
    if not isinstance(states, dict) or device not in states:
        raise RuntimeError('DynamicVRAM pin state is unavailable')
    return states[device]

def _registered_pin_bytes(model):
    pin_state = _dynamic_pin_state(model)
    total = 0
    for subset in _PIN_SUBSETS:
        state = pin_state.get(subset)
        if state is not None and len(state) > 3:
            total += max(0, int(state[3][0]))
    return total

def _needs_dynamic_release(model):
    if _size_from(model, 'loaded_size') > 0:
        return True
    try:
        return _registered_pin_bytes(model) > 0
    except RuntimeError:
        return True

def _cleanup_prefetch_queues():
    """Drop references that may still pin a DynamicVRAM VBAR range."""
    try:
        import comfy.model_prefetch as model_prefetch
    except ImportError:
        return False
    cleanup = getattr(model_prefetch, 'cleanup_prefetch_queues', None)
    if not callable(cleanup):
        return False
    cleanup()
    return True

def _release_dynamic_gpu_keep_unregistered_host(model, model_management):
    """Release inactive GPU residency/registration while preserving host data."""
    try:
        ram_before = _size_from(model, 'loaded_ram_size')
        pin_state = _dynamic_pin_state(model)
        if bool(pin_state.get('active', False)):
            raise RuntimeError('refusing to preserve host cache while DynamicVRAM is active')
        unregister = getattr(model, 'unregister_inactive_pins', None)
        if not callable(unregister):
            raise AttributeError('dynamic patcher has no unregister_inactive_pins method')
        subsets = _subsets(pin_state)
        if not subsets or any(k.startswith(('weights-', 'patches-')) and k not in subsets for k in pin_state):
            raise RuntimeError('unsupported host buffer layout')
        unregister(1e+32, subsets=subsets)
        registered_after = _registered_pin_bytes(model)
        if registered_after != 0 or _size_from(model, 'pinned_memory_size'):
            raise RuntimeError(f'host-cache release left {registered_after} bytes CUDA-registered')
        partially_unload = getattr(model, 'partially_unload', None)
        if not callable(partially_unload):
            raise AttributeError('dynamic patcher has no partially_unload method')
        partially_unload(None, 1e+32)
        loaded_after = _size_from(model, 'loaded_size')
        if loaded_after != 0:
            raise RuntimeError(f'host-cache release left {loaded_after} bytes logically on GPU')
        retained_ram = _size_from(model, 'loaded_ram_size')
        if retained_ram != ram_before:
            raise RuntimeError(f'host-cache size changed during unregister-only release: {ram_before} -> {retained_ram} bytes')
        return True
    except Exception as error:
        LOGGER.warning('H3 host-cache phase release failed; falling back to full detach: %s', type(error).__name__)
        model_management.unload_model_and_clones(model, unload_additional_models=False, all_devices=True)
        return False

def _trim(model, target):
    held = _host_bytes(model)
    if held <= target:
        return held
    if _registered_pin_bytes(model) or _size_from(model, 'loaded_size') or not _prior_stage_idle(model):
        raise RuntimeError('cannot trim active host buffers')
    model.partially_unload_ram(held - target, subsets=_subsets(_dynamic_pin_state(model)))
    left = _host_bytes(model)
    if left > target or _registered_pin_bytes(model):
        raise RuntimeError('incomplete host trim')
    return left

def _release_prior_stage_full_detach(model, model_management):
    model_management.unload_model_and_clones(model, unload_additional_models=False, all_devices=True)

def _is_cuda_dynamic(model):
    is_dynamic = getattr(model, 'is_dynamic', None)
    if not callable(is_dynamic) or not bool(is_dynamic()):
        return False
    device = getattr(model, 'load_device', None)
    return getattr(device, 'type', None) == 'cuda'

class PriorStageDynamicModelReleaser:
    """Release inactive DynamicVRAM models at H3 entry.

    ComfyUI marks models from an earlier execution phase as not currently used
    when it prepares the sampler's active model set. Dynamic-to-dynamic loads
    intentionally leave those models resident for demand paging. On a 16 GiB
    V100 that can leave too little physical space for the first H3 weight page.
    Idle H3 encoders and VAEs may retain native host buffers within budget.
    """

    def __init__(self):
        self._lock = threading.Lock()

    def begin_h3_forward(self):
        with self._lock:
            import comfy.model_management as model_management
            all_models = list(model_management.loaded_models())
            active_models = list(model_management.loaded_models(only_currently_used=True))
            protected = _requested_model_keys(active_models)
            _release_prior(all_models, protected, active_models, model_management, forward=True)

def _model_key(model):
    clone_uuid = getattr(model, 'clone_base_uuid', None)
    return ('clone', clone_uuid) if clone_uuid is not None else ('id', id(model))

def _is_phase_managed(model):
    """Recognize managed H3 patchers across clone and parent transitions."""
    if bool(getattr(model, MODEL_MARKER, False)):
        return True
    attachments = getattr(model, 'attachments', None)
    if isinstance(attachments, dict) and bool(attachments.get(MODEL_ATTACHMENT, False)):
        return True
    key = _model_key(model)
    with _managed_keys_lock:
        return key in _managed_model_keys

def mark_phase_managed(model):
    """Mark an optimized H3 ModelPatcher for cross-prompt phase release.

    ComfyUI copies ``attachments`` when cloning a ModelPatcher but does not
    copy arbitrary instance attributes. LoadedModel may also fall back from a
    collected child clone to an unmarked parent. Registering clone_base_uuid
    therefore provides the stable identity, while the attribute and attachment
    retain backward compatibility and keep the model marker available across clones.
    """
    setattr(model, MODEL_MARKER, True)
    attachments = getattr(model, 'attachments', None)
    if isinstance(attachments, dict):
        attachments[MODEL_ATTACHMENT] = True
    with _managed_keys_lock:
        _managed_model_keys.add(_model_key(model))
    return model

def _requested_model_keys(models):
    requested = set()
    pending = list(models)
    seen = set()
    while pending:
        model = pending.pop()
        if id(model) in seen:
            continue
        seen.add(id(model))
        requested.update(_protection_keys(model))
        nested = getattr(model, 'model_patches_models', None)
        if callable(nested):
            pending.extend(nested())
    return requested

def _protection_keys(model):
    keys = {_model_key(model)}
    inner = getattr(model, 'model', None)
    if inner is not None:
        keys.add(('inner', id(inner)))
    return keys

def _prior_stage_idle(model):
    """Require a completed Comfy node boundary and no native page owner.

    reset_cast_buffers clears `active` after a node finishes and synchronizes
    its casts. `current_prompt`/LoadedModel.currently_used instead describe
    graph/load membership and can still be true for an already finished TE.
    Full detach affects clones/all devices, so check all inner-model devices.
    Unknown ownership keeps the existing model resident conservatively.
    """
    inner = getattr(model, 'model', None)
    pins = getattr(inner, 'dynamic_pins', None)
    vbars = getattr(inner, 'dynamic_vbars', None)
    if not isinstance(pins, dict) or not pins or (not isinstance(vbars, dict)):
        return False
    if any((not isinstance(state, dict) or state.get('active', True) for state in pins.values())):
        return False
    for vbar in vbars.values():
        residency = getattr(vbar, 'get_residency', None)
        if not callable(residency):
            return False
        if any((int(value) & 2 for value in residency())):
            return False
    return True

def _detach(model, mm):
    _release_prior_stage_full_detach(model, mm)
    if any(item is model for item in mm.loaded_models()):
        raise RuntimeError('prior-stage detach left a model loaded')

def _keep_encoder(model, incoming, mm):
    # No tensor or prompt output is held by this node. Comfy retains ownership
    # of patch identity, dirty-state checks, clone tracking and RAM eviction.
    try:
        state = _dynamic_pin_state(model)
        fast = state.get('fast_disk', getattr(model, 'fast_disk', None))
        held = _host_bytes(model)
        limit = budget.encoder_target(budget.memory(), held, incoming, fast) if isinstance(fast, bool) else 0
        if limit:
            if _needs_dynamic_release(model):
                if not _release_dynamic_gpu_keep_unregistered_host(model, mm):
                    return
            if _trim(model, limit):
                setattr(model.model, _RETAINED, True)
                return
    except Exception as exc:
        LOGGER.warning('Inactive encoder cache discarded: %s', type(exc).__name__)
    _detach(model, mm)

_VAE_HELD = '_h3_v100_inactive_vae'
_VAE_TYPES = {
    ('comfy.ldm.minimax.vae', 'MiniMaxH3VideoVAE'),
    ('comfy.ldm.minimax.audio_vae', 'MiniMaxH3AudioVAE'),
}

def _vae_type(model):
    return next((c.__name__ for c in type(model.model).__mro__
                 if (c.__module__, c.__name__) in _VAE_TYPES), None)

def _vae_held(model):
    # Do not allocate, copy, or substitute any weight. Keep only Comfy's
    # own read-only dynamic buffers, under their original model/device.
    try:
        if not _vae_type(model) or any(getattr(model, k, None) for k in
                ('patches', 'object_patches', 'hook_patches', 'weight_wrapper_patches')):
            return 0
        state = _dynamic_pin_state(model)
        if state.get('writable', True) or state.get('failed', False) or not isinstance(state.get('fast_disk'), bool):
            return 0
        held = _host_bytes(model)
        if held > 0 and held == _size_from(model, 'loaded_ram_size'):
            return held
    except Exception:
        pass
    return 0

def _balance_vaes(candidates, incoming, mm, primary, *, entering):
    # Unload peers first under pressure. Keep one allocation per role/device,
    # preferring the most recently used patcher in Comfy's loaded list.
    rows = []
    seen = set()
    for m in candidates:
        if not any(x is m for x in mm.loaded_models()) or not _prior_stage_idle(m):
            continue
        role = (_vae_type(m), m.load_device)
        held = _vae_held(m)
        if not held or role in seen:
            if entering or getattr(m, _VAE_HELD, False):
                _detach(m, mm)
            continue
        seen.add(role)
        rows.append((m, held))
    if not rows:
        return
    limit = budget.vae_target(budget.memory(), sum(n for _, n in rows), incoming)
    plans = []
    for m, held in sorted(rows, key=lambda row: (row[0].load_device != primary, row[1])):
        target = min(held, limit)
        if target < min(held, 128*budget.MiB):
            target = 0
        limit -= target
        plans.append((m, target, held))
    for m, target, held in reversed(plans):
        if not any(x is m for x in mm.loaded_models()) or not _prior_stage_idle(m):
            continue
        if not entering and target == held:
            continue
        try:
            if target:
                if _needs_dynamic_release(m) and not _release_dynamic_gpu_keep_unregistered_host(m, mm):
                    continue
                if _trim(m, target):
                    setattr(m, _VAE_HELD, True)
                    continue
        except Exception as exc:
            LOGGER.warning('Discarding idle H3 VAE buffers: %s', type(exc).__name__)
        _detach(m, mm)


def _forward_vae_pressure(candidates, mm):
    """Already parked VAEs own no CUDA pages. Never clear the live graph for them."""
    parked = [m for m in candidates if getattr(m, _VAE_HELD, False)
              and _vae_type(m) and not _needs_dynamic_release(m)]
    if not parked:
        return candidates
    # No model is being loaded at a repeated forward. Its memory has
    # already been charged. Only respond to actual pressure here.
    mem = budget.memory()
    if mem is None or budget.core_deficit(mem, 0):
        _balance_vaes(parked, 0, mm, None, entering=False)
    parked_ids = {id(m) for m in parked}
    return [m for m in candidates if id(m) not in parked_ids]

def _release_prior(loaded, protected, incoming, mm, *, forward=False):
    candidates = []
    for model in loaded:
        if not _is_cuda_dynamic(model) or _protection_keys(model) & protected:
            continue
        if not _prior_stage_idle(model):
            protected.update(_protection_keys(model))
        elif not _is_phase_managed(model):
            candidates.append(model)
    candidates = [m for m in candidates if not _protection_keys(m) & protected]
    if not candidates:
        return
    # Leave unrelated and ambiguous model lifetimes on the original policy.
    encoders = [m for m in candidates if _is_encoder(m)]
    encoder = encoders[0] if len(encoders) == 1 else None
    if forward:
        candidates = _forward_vae_pressure(candidates, mm)
    if forward and encoder is not None and getattr(encoder.model, _RETAINED, False) and not _needs_dynamic_release(encoder):
        candidates.remove(encoder)
        encoder = None
    if not candidates:
        return
    _cleanup_prefetch_queues()
    vaes = [m for m in candidates if _vae_type(m)]
    demand = _incoming(incoming) if vaes or encoder is not None else None
    if vaes:
        primary = next((m.load_device for m in incoming if _is_phase_managed(m)), None)
        _balance_vaes(vaes, demand, mm, primary, entering=True)
    for model in candidates:
        if _vae_type(model):
            continue
        if model is not encoder and any(item is model for item in mm.loaded_models()) and _prior_stage_idle(model):
            _detach(model, mm)
    if encoder is not None and any(item is encoder for item in mm.loaded_models()) and _prior_stage_idle(encoder):
        _keep_encoder(encoder, demand, mm)
    if not forward:
        trim = getattr(mm, 'soft_empty_cache', None)
        if callable(trim):
            trim()

def _release_before_h3_load(models, requested_keys, model_management):
    if any(_is_phase_managed(m) for m in models):
        _release_prior(list(model_management.loaded_models()), set(requested_keys), models, model_management)

def _balance_inactive(models, requested, mm):
    # Prefer the expensive main model over a disposable text cache. Reassess
    # on handoff (including TE changes), never between MLP chunks.
    loaded = list(mm.loaded_models())
    retained = [m for m in loaded if getattr(m, _VAE_HELD, False) and _is_cuda_dynamic(m)]
    spare = []
    if retained:
        protected = set(requested)
        for m in loaded:
            if _is_cuda_dynamic(m) and not _prior_stage_idle(m):
                protected.update(_protection_keys(m))
        spare = [m for m in retained if not _protection_keys(m) & protected]
        if spare:
            demand = _incoming(models)
            _balance_vaes(spare, demand, mm, getattr(models[0], 'load_device', None)
                          if models else None, entering=False)
    idle = [m for m in loaded if not _protection_keys(m) & requested and _is_cuda_dynamic(m)
            and (_is_phase_managed(m) or getattr(m.model, _RETAINED, False)) and _prior_stage_idle(m)]
    if not idle:
        return
    if not spare:
        demand = _incoming(models)
    switch = any(_is_encoder(m) for m in models)
    for m in idle:
        if _is_phase_managed(m) or not _is_encoder(m):
            continue
        if not any(x is m for x in mm.loaded_models()):
            continue
        if switch:
            _detach(m, mm)
        else:
            _keep_encoder(m, demand, mm)
    for m in idle:
        if not _is_phase_managed(m) or not any(x is m for x in mm.loaded_models()):
            continue
        deficit = budget.core_deficit(budget.memory(), demand)
        if not deficit or _needs_dynamic_release(m):
            continue
        try:
            _trim(m, max(0, _host_bytes(m) - deficit))
        except Exception as exc:
            LOGGER.warning('Inactive H3 pressure trim failed: %s', type(exc).__name__)
            _detach(m, mm)

def _te_ready(models):
    # Limit this to the H3 video encoder at a managed phase boundary.
    if len(models) != 1:
        return None
    m = models[0]
    if not _is_encoder(m) or not _is_cuda_dynamic(m):
        return None
    # Comfy's set_model_compute_dtype registers this option even on an
    # unpatched H3 encoder. It neither adds nor replaces a weight.
    if set(getattr(m, 'object_patches', {}) or ()) - {'manual_cast_dtype'}:
        return None
    if any(getattr(m, name, None) for name in
           ('patches', 'weight_wrapper_patches', 'hook_patches')):
        return None
    return m

def _te_ceiling(free, total, mem, fast, held):
    """Optional ceiling, never a reservation. Leave native policy under host pressure."""
    if mem is None or mem.total <= 0 or not isinstance(fast, bool):
        return 0
    reserve = budget.headroom(mem)
    room = min(mem.available, mem.commit_free) - reserve
    # NVMe may need additional host pages as the streamed region expands.
    # Conventional storage already backs the weights in system memory.
    if room < (4 if fast else 1)*budget.GiB:
        return 0
    if fast and (held >= mem.total//8 or mem.total//8 - held < 512*budget.MiB):
        return 0
    # Two cast streams (including the token embedding), temporary dequant,
    # CUDA pool and a margin for other users of this device.
    page = 32 * budget.MiB
    cap = min(total * 5 // 8, free - 5 * budget.GiB)
    return cap // page * page if cap >= 4*budget.GiB else 0

def _te_limit(m, requested, mm):
    import torch
    dev = m.load_device
    vb = m.model.dynamic_vbars.get(dev)
    state = _dynamic_pin_state(m)
    if (vb is None or not callable(getattr(vb, 'set_watermark', None))
            or not callable(getattr(vb, 'get_watermark', None)) or vb.loaded_size()
            or state.get('writable', True) or state.get('failed', False)):
        return
    if torch.cuda.get_device_capability(dev) != (7, 0):
        return
    total = torch.cuda.get_device_properties(dev).total_memory
    if not 14*budget.GiB <= total <= 17*budget.GiB:
        return
    loaded = list(mm.loaded_models())
    if not any(_is_phase_managed(x) and x.load_device == dev and _is_cuda_dynamic(x)
               and _dynamic_pin_state(x).get('current_prompt', False) for x in loaded):
        return
    # Only release idle local VAE pages. Leave its device-independent state,
    # patcher, native host buffers and peer entirely under Comfy's control.
    protected = set(requested)
    idle = []
    for other in loaded:
        if not _is_cuda_dynamic(other) or not _vae_type(other):
            continue
        if not _prior_stage_idle(other):
            protected.update(_protection_keys(other))
        elif other.load_device == dev:
            idle.append(other)
    for other in idle:
        if _protection_keys(other) & protected:
            continue
        old = _dynamic_pin_state(other)
        if old.get('writable', True) or old.get('failed', False):
            continue
        prior = other.model.dynamic_vbars.get(dev)
        if prior is not None and callable(getattr(prior, 'free_memory', None)):
            n = prior.loaded_size()
            if n > 0:
                prior.free_memory(n)
    free, _ = torch.cuda.mem_get_info(dev)
    cap = _te_ceiling(free, total, budget.memory(), state.get('fast_disk'), _host_bytes(m))
    # Only lower a fresh, empty encoder. Never raise an existing limit.
    if cap and cap < vb.get_watermark() * 32 * budget.MiB:
        try:
            vb.set_watermark(cap)
        except RuntimeError as exc:
            if str(exc) != 'VBAR set_watermark failed':
                raise
            # The runtime may refuse a new limit. Keep its own paging.

def install_load_phase_guard():
    """Release an inactive optimized H3 before the next model is loaded.

    ComfyUI intentionally keeps DynamicVRAM models resident when switching to
    another DynamicVRAM model. That is normally useful, but after an H3 pass it
    can leave too little physical VRAM for the next prompt's text-encoder VBAR
    page. AIMDO aborts the process instead of raising a recoverable Python OOM.
    The guard is installed once and only evicts ModelPatchers explicitly marked
    by this node; unrelated DynamicVRAM models keep ComfyUI's normal policy.
    """
    with _install_lock:
        import comfy.model_management as model_management
        current = model_management.load_models_gpu
        if getattr(current, LOAD_GUARD_MARKER, False):
            return False

        def guarded_load_models_gpu(models, *args, **kwargs):
            models = list(models)
            requested_keys = _requested_model_keys(models)
            _release_before_h3_load(models, requested_keys, model_management)
            stale = [model for model in list(model_management.loaded_models()) if _is_phase_managed(model) and (not _protection_keys(model) & requested_keys) and _needs_dynamic_release(model)]
            if stale:
                _cleanup_prefetch_queues()
                for model in stale:
                    if any(item is model for item in model_management.loaded_models()) and _prior_stage_idle(model):
                        _release_dynamic_gpu_keep_unregistered_host(model, model_management)
                soft_empty_cache = getattr(model_management, 'soft_empty_cache', None)
                if callable(soft_empty_cache):
                    soft_empty_cache()
            if not any(_is_phase_managed(m) for m in models):
                _balance_inactive(models, requested_keys, model_management)
            result = current(models, *args, **kwargs)
            try:
                encoder = _te_ready(models)
                if encoder is not None:
                    _te_limit(encoder, requested_keys, model_management)
            except (AttributeError, TypeError, ImportError, KeyError, ValueError, NotImplementedError):
                pass
            return result
        setattr(guarded_load_models_gpu, LOAD_GUARD_MARKER, True)
        setattr(guarded_load_models_gpu, LOAD_GUARD_ORIGINAL, current)
        model_management.load_models_gpu = guarded_load_models_gpu
        return True
