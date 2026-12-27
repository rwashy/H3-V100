"""One-shot reuse of a streamed projection. No pages or adapters cached."""
import torch
from dataclasses import replace
from .fp8_pages import ACTIVE

def _fast_cast_supported(layer):
    """Only Comfy may acquire or recycle weights-fast and patches-fast."""
    from comfy.memory_management import vram_aligned_size
    patch=layer.weight_lowvram_function
    state=layer._pin_state
    if (state.get('fast_disk') is not True or getattr(patch,'_pin_state',None) is not state
            or 'weights-fast' not in state or 'patches-fast' not in state):
        return False
    for owner,name in ((layer,'weights-fast'),(patch,'patches-fast')):
        entry=getattr(owner,'_pins',{}).get(name,{})
        if entry.get('dirty'):return False
        buf=entry.get('pin')
        # A missing or unregistered pin is handled by the ordinary synchronous
        # Comfy cast. Never keep a reference while it may rebalance the pins.
        if buf is None:continue
        size=(vram_aligned_size([layer.weight,None]) if owner is layer
              else patch.memory_required())
        if (not isinstance(buf,torch.Tensor) or buf.device.type!='cpu'
                or buf.dtype!=torch.uint8 or buf.ndim!=1 or not buf.is_contiguous()
                or buf.nbytes!=size):
            return False
    return True

def allowed(layer,device,options):
    from . import fp8_output_projection as fp
    if (ACTIVE.get() is None or not fp._projection_enabled(options)
            or not options.get(fp.MERGED) or not options.get(fp.FACTORIZED,True)
            or options.get('prefetch_dynamic_vbars') or hasattr(layer,'_prefetch')
            or layer.weight_lowvram_function.prepared_patches is not None
            or torch.cuda.current_device()!=device.index or torch.cuda.is_current_stream_capturing()
            or torch.cuda.get_device_capability(device)!=(7,0)):
        return False
    try:
        from comfy import ops,model_management as mm
        from .fp8_fusion import eligible
        w=layer.weight
        if (mm.NUM_STREAMS!=0 or not ops.vbar_above_watermark(layer)
                or layer._pin_state['writable']
                or layer._v[0].device!=device.index or w.size(1)<=w.size(0)):
            return False
        if layer._pin_state['fast_disk'] and not _fast_cast_supported(layer):
            return False
        values=eligible(layer.weight_lowvram_function)
        return (values is not None and values[1].size(0)<=128
                and torch.cuda.mem_get_info(device)[0]>w.numel()*10+(384<<20))
    except (ImportError,AttributeError,KeyError,TypeError):
        return False

def remember(result,raw,entry,left,right):
    # The tensor owns these freshly allocated non-VBAR buffers only until
    # bind() or the end of the cast. No module state, no cross-step lifetime.
    if type(result) is torch.Tensor:
        result._h3_readout=(raw,entry[1].weights[:2],left,right)
    return result

def staged(layer,src,device):
    from copy import copy
    from .fp8_factors import packed
    patch=layer.weight_lowvram_function
    entry,=patch.patches[patch.key]
    strength,adapter,model,offset,fn=entry
    up,down=adapter.weights[:2]
    values=None
    if any(p.get('pin') is not None for p in (getattr(patch,'_pins',None) or {}).values()):
        values=packed(patch,device,(up,down,None),ACTIVE.get())
    if values is None:
        left,right=up.to(device),down.to(device)
    else:
        left,right,_=values
    local=copy(patch)
    op=copy(adapter)
    op.weights=(left,right,*adapter.weights[2:])
    local.prepared_patches=[(strength,op,model,offset,fn)]
    result=local(src.to(dtype=torch.float32).dequantize())
    return remember(result,src._qdata,entry,left,right)

def bind(dense,host,*,primary=False):
    state=ACTIVE.get()
    item=getattr(dense,'_h3_readout',None)
    if item is None or state is None:return host
    del dense._h3_readout
    raw,(up,down),left,right=item
    if (up is not host.up or down is not host.down or raw.dtype!=host.base.dtype
            or raw.shape!=host.base.shape or raw.device!=dense.device
            or raw.shape!=dense.shape):return host
    state.stats['shared_primary' if primary else 'shared_projection']+=1
    return replace(host,base=raw,up=left,down=right)
