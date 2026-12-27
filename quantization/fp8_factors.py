"""Read compressed factors from the current LowVramPatch, never from another adapter."""
import torch
from ..memory import host_budget

def packed(patch,device,values,state,*,prime=False):
    from comfy import model_management as mm
    if (getattr(mm,'NUM_STREAMS',-1)!=0 or getattr(mm,'DISABLE_PINNED_MEMORY',True)
            or not callable(getattr(patch,'memory_required',None)) or not callable(getattr(patch,'prepare',None))
            or patch.prepared_patches is not None
            or torch.cuda.current_device()!=device.index or torch.cuda.is_current_stream_capturing()):
        return None
    up,down,gain=values
    if not (up.is_contiguous() and down.is_contiguous()):return None
    size=patch.memory_required()
    if not 0<size<=32<<20:return None
    pins=getattr(patch,'_pins',{})
    host=None
    for name in ('patches','patches-loaded'):
        part=pins.get(name,{})
        host=part.get('pin')
        if host is None:continue
        if prime:return None
        if (part.get('dirty') or host.ndim!=1 or host.dtype!=torch.uint8 or host.device.type!='cpu'
                or host.numel()!=size or not host.is_contiguous()):return None
        if not part.get('registered'):
            from comfy.pinned_memory import get_pin
            if get_pin(patch,subset=name) is not host or not part.get('registered'):return None
            state.stats['factor_registered']+=1
        break
    if host is None:
        # Use Comfy's low-VRAM patch layout, budget and eviction owner. Do not
        # evict other weights just to make room for an optional transfer.
        try:
            from comfy import pinned_memory as pm
            name='patches-loaded'
            if (name not in patch._pin_state or patch._pin_state['writable']
                    or patch._pin_state['fast_disk'] or mm.MAX_PINNED_MEMORY-mm.TOTAL_PINNED_MEMORY<state.stats["triplet_reserved"]+size+(256<<20)
                    or not host_budget.allow_optional(size)
                    or state.stats['factor_new_bytes']+size>1536<<20):
                return None
        except (ImportError,KeyError,TypeError,AttributeError):
            return None
        pm.pin_memory(patch,subset=name,size=size)
        part=getattr(patch,'_pins',{}).get(name,{})
        host=part.get('pin')
        if host is None:return None
        # Ask Comfy for the exact gathered layout but fill from the same
        # mapped tensors used by the unfused reference, not a file-slice read.
        view,=patch.prepare(host,None,copy=False,commit=False)
        dst_up,dst_down=view[1].weights[:2]
        dst_up.copy_(up)
        dst_down.copy_(down)
        if prime:state.stats['factor_early']+=1
        state.stats['factor_new_bytes']+=size
        state.stats['factor_new']+=1
        if prime or not part.get('registered'):return None
    data=host.to(device=device,non_blocking=False)
    entry,=patch.prepare(data,None,copy=False,commit=False)
    left,right=entry[1].weights[:2]
    if any(t.device!=device or t.shape!=ref.shape or t.dtype!=ref.dtype for t,ref in ((left,up),(right,down))):
        return None
    state.stats['factor_'+name+'_'+str(up.shape[0])]+=1
    return left,right,gain
