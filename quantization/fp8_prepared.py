"""Use Comfy's own synchronous cast for a single streamed FP8 LoRA projection."""
import torch
from . import fp8_fusion

def fast_merge(layer,device,stats,*,session=None):
    """Streamed QKV and MLP down projection, shared by both card modes."""
    try:
        from .fp8_readout_reuse import _fast_cast_supported
        w=layer.weight
        name={(21504,5376):'qkv',(5376,14336):'fc2'}.get(tuple(w.shape))
        if name is None:return None
        if (w._qdata.dtype!=torch.float8_e4m3fn or w._params.scale.numel()!=1
                or not _fast_cast_supported(layer)):
            stats['fast_layout_skip']+=1
            return None
        factors=fp8_fusion.eligible(layer.weight_lowvram_function)
        if factors is None:return None
        up,down,_=factors
        if (up.ndim!=2 or down.ndim!=2 or up.shape!=(w.size(0),down.size(0))
                or down.size(1)!=w.size(1)):return None
        # FP8 source, FP16 result, prepared factors and any half casts.
        need=3*w.numel()+sum(x.nbytes+2*x.numel() for x in (up,down))
        if torch.cuda.mem_get_info(device)[0]<=need+(384<<20):
            stats['fast_budget_skip']+=1
            return None
    except (ImportError,AttributeError,KeyError,TypeError,ValueError,IndexError):
        return None
    try:
        if name == 'qkv' and session is not None and not hasattr(layer, '_prefetch'):
            from .fp8_triplet import streamed
            result = streamed(layer, device, session, fast=True)
            if result is not None:
                stats['fast_triplet_stream'] += 1
                stats['fast_qkv_fused'] += 1
                return result
        result=try_merge(layer,device,stats)
    except torch.cuda.OutOfMemoryError:
        stats['fast_fusion_oom']+=1
        return None
    stats['fast_'+name+('_fused' if result is not None else '_fallback')]+=1
    return result

def try_merge(layer,device,stats,*,readout=False):
    # Called from fp8_pages.borrow after _policy, read-only, device and capture guards.
    try:
        from comfy import ops,model_management as mm
        from comfy.memory_management import interpret_gathered_like
        if (mm.NUM_STREAMS!=0 or not callable(getattr(ops,'cast_modules_with_vbar',None))
                or not callable(getattr(ops,'uncast_bias_weight',None))
                or not callable(getattr(mm,'sync_stream',None))
                or hasattr(layer,'_prefetch') or layer._combined_linear is not None
                or getattr(layer,'bias_lowvram_function',None) is not None
                or layer.weight._params.scale.dtype!=torch.float32
                or layer.weight._qdata.numel()%4 or not layer.weight._qdata.is_contiguous()):
            return None
        patch=layer.weight_lowvram_function
        values=fp8_fusion.eligible(patch)
        if values is None:return None
        up,down,gain=values
        entry=patch.patches[patch.key][0]
        source=layer.weight
        fast=bool(layer._pin_state['fast_disk'])
        nonblocking=mm.device_supports_non_blocking(device)
    except (AttributeError,ImportError,KeyError,TypeError):
        return None
    # Only the synchronous path owns fresh torch buffers. Never take an
    # external prefetch, a shared stream buffer or an evictable page.
    stream=None
    info=None
    try:
        compute=torch.float32 if readout else torch.float16
        stream=ops.cast_modules_with_vbar([layer],layer.weight.dtype,device,compute,nonblocking)
        info=layer._prefetch
        mm.sync_stream(device,stream)
        if (stream is not None or info.get('signature',True) is not None
                or info.get('resident',True) or info.get('needs_cast',True)
                or patch is not layer.weight_lowvram_function or patch.patches[patch.key][0] is not entry):
            stats['stream_layout_fallback']+=1
            return None
        prepared=patch.prepared_patches
        if not isinstance(prepared,(tuple,list)) or len(prepared)!=1:return None
        strength,adapter,model,offset,fn=prepared[0]
        if (type(adapter) is not type(entry[1]) or strength!=entry[0] or model!=1
                or offset is not None or fn is not None):return None
        left,right,alpha,mid,dora,reshape=adapter.weights
        if (alpha!=entry[1].weights[2] or any(t is not None for t in (mid,dora,reshape))
                or any(t.device!=device or t.shape!=ref.shape or t.dtype!=ref.dtype
                       for t,ref in ((left,up),(right,down)))):return None
        src,bias=interpret_gathered_like(info['cast_geometry'],info['xfer_dest'])
        if (bias is not None or src._layout_cls!=layer.weight._layout_cls
                or src._qdata.shape!=layer.weight.shape):return None
        if fast and (source is not layer.weight or src._qdata.device!=device
                    or src._qdata.dtype!=source._qdata.dtype or not src._qdata.is_contiguous()
                    or src._params.scale.device!=device or src._params.scale.dtype!=source._params.scale.dtype
                    or src._params.scale.shape!=source._params.scale.shape
                    or entry[1].weights[0] is not up or entry[1].weights[1] is not down):
            stats['stream_layout_fallback']+=1
            return None
        if readout:
            from .fp8_readout_reuse import remember
            result=patch(src.to(dtype=torch.float32).dequantize())
            stats['stream_readout']+=1
            if fast:stats['fast_stream_readout']+=1
            return remember(result,src._qdata,entry,left,right)
        result=fp8_fusion.merge(src,device,left,right,gain)
        if result is not None:
            layer._v_signature=None
            stats['stream_fused_'+str(result.size(0))]+=1
        return result
    finally:
        if info is None:
            # A failed allocation may have populated the patch before Comfy
            # published the cast. The precondition excluded any prior owner.
            if not hasattr(layer,'_prefetch') and patch.prepared_patches is not None:
                patch.clear_prepared()
        elif getattr(layer,'_prefetch',None) is info:
            patch.clear_prepared()
            if not info.get('resident'):layer._v_signature=None
            del layer._prefetch
            if info.get('signature') is not None:
                ops.uncast_bias_weight(layer,None,None,(None,device,None))
            if stream is not None:stream.wait_stream(mm.current_stream(device))
