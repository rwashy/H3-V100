"""One sampler, one copy of each validated block-diagonal CPU adapter."""
import ctypes as c
from functools import lru_cache
from pathlib import Path
import torch
from ..memory import host_budget
from .fp8_pages import _identity

@lru_cache(maxsize=1)
def packer():
    try:
        if torch.backends.cpu.get_cpu_capability() not in ('AVX2','AVX512'):return None
        fn=c.CDLL(str((Path(__file__).resolve().parents[1] / "native" / 'h3_qkv_pack.dll'))).pack3
        fn.argtypes=[c.c_void_p]*3+[c.c_int]*3
        fn.restype=c.c_int
        return fn
    except (OSError,AttributeError):
        return None

def compact(layer,device,values,state):
    if values is None or state is None:return None
    up,down,gain=values
    # Limit BMM to the layout and accumulation mode tested on SM70.
    if (up.shape!=(21504,384) or down.shape!=(384,5376)
            or up.dtype!=torch.bfloat16 or down.dtype!=torch.bfloat16
            or not up.is_contiguous() or not down.is_contiguous()
            or up.is_neg() or down.is_neg()
            or torch.backends.cuda.matmul.allow_fp16_accumulation
            or torch.cuda.current_device()!=device.index
            or torch.cuda.is_current_stream_capturing()
            or torch.cuda.get_device_capability(device)!=(7,0) or packer() is None):
        return None
    patch=layer.weight_lowvram_function
    entry=patch.patches[patch.key][0]
    key=(device,id(patch),patch.key,id(entry),id(entry[1]),gain,_identity(up),_identity(down))
    old=state.triplets.get(layer)
    if old is not None:
        if old[0]==key and old[1] is patch and old[2] is entry and old[3] is up and old[4] is down:
            return old[-1]
        state.stats['triplet_change']+=1
        del state.triplets[layer]
        del old
    size=up.nbytes//3+down.nbytes
    # 13 * 9.1875 MiB fits in one 128 MiB allocator bin. Never recycle
    # a submitted slice, including after patch changes or asynchronous H2D.
    bin_size=128<<20
    slots=bin_size//size
    try:
        from comfy import model_management as mm
        if mm.NUM_STREAMS!=0 or mm.DISABLE_PINNED_MEMORY or not slots:return None
        used=state.stats['triplet_reserved']
        if state.triplet_slab is None or state.triplet_slot>=slots:
            if (used+bin_size>512<<20
                    or mm.MAX_PINNED_MEMORY-mm.TOTAL_PINNED_MEMORY<used+bin_size+(512<<20)
                    or not host_budget.allow_optional(bin_size+(512<<20))):
                state.stats['triplet_pressure']+=1
                return None
            try:
                slab=torch.empty(slots*size//2,dtype=up.dtype,device='cpu',pin_memory=True)
            except (MemoryError,RuntimeError):
                state.stats['triplet_unavailable']+=1
                return None
            state.triplet_slab=slab.view(slots,size//2)
            state.triplet_slot=0
            state.stats['triplet_reserved']+=bin_size
        if state.triplet_slab.size(1)*2!=size:
            state.stats['triplet_pressure']+=1
            return None
        buf=state.triplet_slab[state.triplet_slot]
    except (ImportError,AttributeError,MemoryError,torch.OutOfMemoryError):
        state.stats['triplet_unavailable']+=1
        return None
    if not packer()(up.data_ptr(),down.data_ptr(),buf.data_ptr(),up.size(0),up.size(1),down.size(1)):
        buf=None
        state.stats['triplet_not_diagonal']+=1
    else:
        state.triplet_slot+=1
        state.stats['triplet_bytes']+=size
    state.triplets[layer]=(key,patch,entry,up,down,buf)
    return buf

def multiply(src,device,buf,gain,state):
    from .fp8_fusion import finish
    if (src._qdata.device!=device or tuple(src._qdata.shape)!=(21504,5376)
            or src._qdata.dtype!=torch.float8_e4m3fn):return None
    v=buf.to(device=device,non_blocking=True)
    q,d=v.split((21504*128,384*5376))
    delta=torch.bmm(q.view(3,7168,128).half(),d.view(3,128,5376).half()).view(21504,5376)
    result=finish(src._qdata,src._params.scale,delta,gain)
    if result is not None:state.stats['triplet_hits']+=1
    return result

def streamed(layer,device,state,*,fast=False):
    # No external Comfy cast. Only an existing, immutable host pin can be borrowed.
    from .fp8_fusion import eligible
    from .lora_host import from_existing_pin
    try:
        name = 'weights-fast' if fast else 'weights'
        pin=layer._pins.get(name,{})
        # Let Comfy create or re-register any NVMe buffer by the normal cast.
        # Borrow only the live raw base. No ownership of a patches-fast pin.
        if fast and (not pin.get('registered') or layer._pin_state.get('fast_disk') is not True
                     or layer.weight._params.scale.dtype != torch.float32
                     or not layer.weight._qdata.is_contiguous() or layer.bias is not None):
            return None
        if (pin.get('dirty') or pin.get('pin') is None or layer._combined_linear is not None
                or getattr(layer,'bias_lowvram_function',None) is not None):return None
        values=eligible(layer.weight_lowvram_function)
        buf=compact(layer,device,values,state)
        if buf is None:return None
        if fast and (layer._pins.get(name) is not pin or not pin.get('registered')
                     or pin.get('dirty') or hasattr(layer, '_prefetch')):
            return None
        if not pin.get('registered'):
            from comfy.pinned_memory import get_pin
            if get_pin(layer,subset='weights') is not pin['pin'] or not pin.get('registered'):return None
        src=from_existing_pin(layer,device)
        if src is None:return None
        result=multiply(src,device,buf,values[2],state)
        if result is not None:
            state.stats['stream_fused_21504']+=1
            state.stats['triplet_stream']+=1
        return result
    except (ImportError,AttributeError,KeyError,TypeError,ValueError,IndexError,torch.OutOfMemoryError):
        return None
