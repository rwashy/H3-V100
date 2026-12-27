"""Keep pristine FP8 in evictable Comfy pages for an individual sampler.

No merged weight or tensor view is retained. Reacquire native page ownership
and verify generation before every use. Optional QKV copies are owned separately
by the sampler-local overlap store. An ordinary Comfy cast always faults
again after this path, since the native signature refers to a patched weight.
"""
from contextvars import ContextVar
from collections import Counter
from contextlib import contextmanager
import torch

ACTIVE=ContextVar("h3_fp8_pages",default=None)

class Session:
    def __init__(self):
        self.pages={}
        self.triplets={}
        self.triplet_slab=None
        self.triplet_slot=0
        self.stats=Counter()
        self.host_hints=set()
        self.host_worker=None
        self.host_job=None
        self.shards=None
        self.rope_table=None
        self.overlap=None

    def close(self):
        if self.overlap is not None:
            self.overlap.close()
            self.overlap=None
        if self.rope_table is not None:
            self.rope_table.close()
            self.rope_table=None
        if self.shards is not None:
            self.shards.clear(True)
            self.shards=None
        if self.host_worker is not None:self.host_worker.shutdown(wait=True)
        self.host_hints.clear()
        self.host_job=self.host_worker=None
        self.pages.clear()
        self.triplets.clear()
        self.triplet_slab=None
        self.triplet_slot=0

@contextmanager
def scope():
    state=Session()
    token=ACTIVE.set(state)
    try:
        yield state
    finally:
        ACTIVE.reset(token)
        state.close()

def _identity(t):
    try:version=t._version
    except RuntimeError:version=None
    return (id(t),t.data_ptr(),version,t.shape,t.stride(),t.dtype)

def borrow(linear,device,dtype):
    state=ACTIVE.get()
    if state is None:return None
    if (dtype!=torch.float16 or hasattr(linear,'_prefetch')
            or getattr(linear.weight_lowvram_function,'prepared_patches',True) is not None
            or torch.cuda.is_current_stream_capturing() or torch.cuda.current_device()!=device.index
            or torch.cuda.get_device_capability(device)!=(7,0)):
        return None
    try:
        from comfy.ops import vbar_above_watermark
        from comfy.memory_management import vram_aligned_size,interpret_gathered_like
        from comfy_aimdo.model_vbar import vbar_fault,vbar_signature_compare,vbar_unpin
        from comfy_aimdo.torch import aimdo_to_tensor
        alloc=linear._v
        if (not isinstance(alloc,tuple) or len(alloc)!=3 or alloc[0].device!=device.index
                or linear._pin_state['writable']):
            state.stats['not_resident_region']+=1
            return None
        streamed=vbar_above_watermark(linear)
        w=linear.weight
        size=vram_aligned_size([w,None])
        if alloc[2]!=size or w._qdata.numel()<16*2**20:
            return None
    except (ImportError,AttributeError,TypeError,KeyError,ValueError):
        state.stats['unsupported']+=1
        return None
    fast=linear._pin_state.get('fast_disk',True)
    if fast:
        from .fp8_prepared import fast_merge
        if streamed:return fast_merge(linear,device,state.stats,session=state)
        # A local page is never a source of LoRA-merged weights here. Reuse
        # only a pristine base that this sampler filled under a live fault.
        try:
            from comfy import model_management as mm
            from .fp8_readout_reuse import _fast_cast_supported
            from .fp8_fusion import eligible
            if (mm.NUM_STREAMS!=0 or not callable(getattr(mm,'cast_to_gathered',None))
                    or tuple(w.shape) not in ((21504,5376),(28672,5376),(5376,14336))
                    or not w._qdata.is_contiguous() or not _fast_cast_supported(linear)
                    or getattr(linear,'bias_lowvram_function',None) is not None
                    or getattr(linear,'_combined_linear',None) is not None):
                state.stats['fast_resident_skip']+=1
                return None
            factors=eligible(linear.weight_lowvram_function)
            if factors is None:return None
            need=2*w.numel()+sum(t.nbytes+2*t.numel() for t in factors[:2])
            if torch.cuda.mem_get_info(device)[0]<need+(384<<20):
                state.stats['fast_resident_low']+=1
                return None
        except (ImportError,AttributeError,KeyError,IndexError,TypeError,ValueError):
            return None
    if streamed:
        from .fp8_prepared import try_merge
        state.stats['not_resident_region']+=1
        if tuple(w.shape)==(21504,5376):
            from .fp8_triplet import streamed as compact_stream
            result=compact_stream(linear,device,state)
            if result is not None:return result
        return try_merge(linear,device,state.stats)
    try:
        if not fast:
            buf=None
            for name in ('weights','weights-loaded'):
                pin=linear._pins.get(name,{})
                if pin.get('dirty'):return None
                buf=pin.get('pin')
                if buf is not None:break
            if (not isinstance(buf,torch.Tensor) or buf.dtype!=torch.uint8 or buf.device.type!='cpu'
                    or buf.ndim!=1 or not buf.is_contiguous() or buf.numel()!=size):
                state.stats['no_clean_pin']+=1
                return None
        key=(device,id(alloc[0]),alloc[1:],id(w),_identity(w._qdata),_identity(w._params.scale))
        previous=state.pages.pop(linear,None)
    except (ImportError,AttributeError,TypeError,KeyError,ValueError):
        state.stats['unsupported']+=1
        return None
    from .lora_precision import _from_source,_UnsupportedSource
    signature=vbar_fault(alloc)
    if signature is None:
        state.stats['pressure']+=1
        return None
    try:
        data=aimdo_to_tensor(alloc,device)
        if data.dtype!=torch.uint8 or data.ndim!=1 or data.numel()!=size or not data.is_contiguous() or data.device!=device:
            state.stats['layout']+=1
            return None
        src=interpret_gathered_like([w,None],data)[0]
        if (src._qdata.shape!=w._qdata.shape or src._qdata.dtype!=w._qdata.dtype
                or src._layout_cls!=w._layout_cls or src._params.scale.dtype!=w._params.scale.dtype):
            return None
        hit=(previous is not None and linear._v_signature is None and previous[0]==key
             and vbar_signature_compare(signature,previous[1]))
        if fast and not hit:
            # Leave a live native owner untouched. A miss is filled directly
            # from Comfy's file-backed tensors, without retaining a host pin.
            if linear._v_signature is not None and vbar_signature_compare(signature,linear._v_signature):
                state.stats['fast_native_owner']+=1
                return None
            linear._v_signature=None
            linear._v_weight=None
            mm.cast_to_gathered([w,None],data,non_blocking=False,stream=None)
        elif not hit:
            # Prime while the previous GPU work can still run. Host pin
            # allocation can evict a buffer, so re-check it before copying.
            from .fp8_fusion import eligible
            from .fp8_factors import packed
            patch=linear.weight_lowvram_function
            if hasattr(patch,'patches'):
                factors=eligible(patch)
                if factors is not None:
                    from .fp8_triplet import compact
                    if compact(linear,device,factors,state) is None:
                        packed(patch,device,factors,state,prime=True)
                    if (linear._pins.get(name) is not pin or pin.get('pin') is not buf
                            or pin.get('dirty') or patch is not linear.weight_lowvram_function):
                        return None
            if pin.get('registered') is False and not state.stats['registration_failed']:
                try:
                    from comfy.pinned_memory import get_pin
                except ImportError:
                    get_pin=None
                registered=get_pin(linear,subset=name) if callable(get_pin) else buf
                if registered is not buf:return None
                state.stats['registered' if pin.get('registered') else 'registration_failed']+=1
            # Invalidate first, even if the copy fails. Leave Comfy's page
            # unclaimed so that no native path can mistake it for a LoRA merge.
            linear._v_signature=None
            linear._v_weight=None
            data.copy_(buf,non_blocking=False)
        state.stats['reuse' if hit else 'load']+=1
        state.stats['saved_bytes' if hit else 'loaded_bytes']+=size
        result=_from_source(linear,device,dtype,source=src)
        if fast:state.stats['fast_reuse' if hit else 'fast_load']+=1
        state.pages[linear]=(key,signature)
        return result
    except (torch.cuda.OutOfMemoryError,_UnsupportedSource):
        state.stats['fallback']+=1
        return None
    finally:
        vbar_unpin(alloc)
