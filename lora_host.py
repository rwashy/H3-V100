"""Borrow an existing Comfy CPU weight buffer for a single synchronous copy."""
import torch

def from_existing_pin(linear,device):
    pins=getattr(linear,'_pins',None)
    state=getattr(linear,'_pin_state',None)
    if not isinstance(pins,dict) or not isinstance(state,dict) or state.get('writable'):
        return None
    try:
        import comfy.memory_management as mem
    except ImportError:
        return None
    size=getattr(mem,'vram_aligned_size',None)
    unpack=getattr(mem,'interpret_gathered_like',None)
    if not callable(size) or not callable(unpack):
        return None
    try:
        expected=size([linear.weight,None])
    except (AttributeError,TypeError,ValueError,NotImplementedError):
        return None
    names=('weights-fast',) if state.get('fast_disk') else ('weights','weights-loaded')
    for name in names:
        part=pins.get(name)
        if not isinstance(part,dict) or part.get('dirty'):continue
        buf=part.get('pin')
        if buf is None:continue
        if (not isinstance(buf,torch.Tensor) or buf.device.type!='cpu' or buf.ndim!=1
                or buf.element_size()!=1 or not buf.is_contiguous()
                or buf.numel()!=expected):
            return None
        # No registration, new host cache, external lifetime, or copy that can
        # outlive an eviction. Use Comfy's tensor layout, including its scale.
        transferred=buf.to(device=device,non_blocking=False)
        try:
            raw=unpack([linear.weight,None],transferred)[0]
            if raw._layout_cls == 'AsymW4A8Int8Layout':
                if raw._layout_cls != linear.weight._layout_cls or raw._qdata.dtype != torch.int8:
                    return None
                for name in ('scale', 's_channel', 'codebook', 'correction'):
                    source = getattr(linear.weight._params, name)
                    received = getattr(raw._params, name)
                    if source is None and received is None:
                        continue
                    if (received is None or source is None or source.shape != received.shape
                            or source.dtype != received.dtype or received.device != transferred.device):
                        return None
            elif raw._qdata.dtype!=torch.float8_e4m3fn:
                return None
            if (raw._qdata.shape!=linear.weight._qdata.shape
                    or raw._layout_cls!=linear.weight._layout_cls
                    or raw._params.scale.shape!=linear.weight._params.scale.shape
                    or raw._params.scale.dtype!=linear.weight._params.scale.dtype):
                return None
        except (AttributeError,TypeError,ValueError,IndexError,NotImplementedError):
            return None
        return raw
    return None
