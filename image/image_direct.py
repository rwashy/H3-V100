"""Sampler-local W4 output prefetch. Only a queue entry sees the merged source.

The real layer, its pin table, its low-VRAM patch and its page signature are
never edited. Comfy still owns the VBAR fault, cast buffer, stream and cleanup.
"""
import ast
import hashlib
import inspect
import math
import textwrap
import types
from collections import Counter
from functools import lru_cache
from contextvars import ContextVar
import torch
from . import image_ref_budget as room

ENABLED = ContextVar("h3_w4_direct",default=True)
ACTIVE = ContextVar("h3_w4_direct_step",default=None)
MAX_BYTES = 1100 << 20

def _tensor(t):
    try:
        version=t._version
    except RuntimeError:
        if not t.is_inference():
            raise
        version=None
    return id(t),t.data_ptr(),version,t.device,t.dtype,t.shape,t.stride()

def _key(layer,device):
    patch=layer.weight_lowvram_function
    entries=patch.patches[patch.key]
    w=layer.weight
    def entry(e):
        scale,op,model,offset,fn=e
        up,down,alpha,mid,dora,reshape=op.weights
        if (type(scale) not in (float,int) or not math.isfinite(scale)
                or (alpha is not None and (type(alpha) not in (float,int) or not math.isfinite(alpha)))
                or model!=1 or any(a is not None for a in (offset,fn,mid,dora,reshape))):
            raise ValueError('dynamic or nonstandard patch')
        return scale,id(op),model,alpha,_tensor(up),_tensor(down)
    return (device,id(w),id(patch),id(entries),patch.key,layer.seed_key,tuple(entry(e) for e in entries),
            tuple(_tensor(t) for t in (w._qdata,w._params.scale,w._params.s_channel,w._params.codebook)))

class _Source:
    """A single non-combined, bias-free, read-only member of the Comfy queue."""
    _combined_linear=None
    _v_signature=None
    weight_lowvram_function=bias_lowvram_function=None
    bias=None
    weight_function=bias_function=()
    def __init__(self,layer,slot):
        self._v=layer._v
        self.key,buf,self.weight,_=slot
        self._pin_state={'fast_disk':False,'writable':False}
        self._pins={'weights':{'pin':buf,'registered':True}}

class _Root:
    def __init__(self,block,state,options,dev):
        self.block,self.state,self.options,self.dev=block,state,options,dev

    def modules(self):
        out=self.block.attn.out_proj
        for layer in self.block.modules():
            if layer is out:
                yield self.state.select(layer,self.options,self.dev)
            else:
                yield layer

class Session:
    def __init__(self):
        self.count=Counter()
        self.slots={}
        self.previous={}
        self.pending={}
        self.step=0
        self.budget=0
        self.stopped=False

    def close(self):
        self.pending.clear()
        self.previous.clear()
        self.slots.clear()
        self.stopped=True

    def enter(self,step,steps):
        if self.stopped or step!=self.step+1 or self.pending:
            self.close()
            return False
        self.step=step
        self.remaining=steps-step
        if step>1:
            try: host=room.snapshot()
            except (RuntimeError,ValueError,OSError,AttributeError):
                self.close()
                return False
            if host.pressured():
                self.count['pressure']+=1
                self.close()
                return False
            self.budget=min(MAX_BYTES,self.count['bytes']+host.budget())
        return True

    def select(self,layer,options,device):
        slot=self.slots.get(layer)
        if slot is None:
            return layer
        from comfy.ops import vbar_above_watermark
        from ..quantization.lora_precision import _policy
        try:
            if (hasattr(layer,'_prefetch') or layer._v_signature is not None
                    or not vbar_above_watermark(layer)):
                self.count['native_residency']+=1
                return layer
            if (_policy(layer,torch.float32,device,options)!='packed'
                    or layer._full_precision_mm or slot[0]!=_key(layer,device)):
                del self.slots[layer]
                self.previous.pop(layer,None)
                self.count['changed']+=1
                return layer
            if not slot[3].query():
                self.count['not_ready']+=1
                return layer
        except (AttributeError,TypeError,KeyError,ValueError,IndexError,OverflowError):
            self.count['unsupported']+=1
            return layer
        src=_Source(layer,slot)
        self.pending[layer]=src
        self.count['selected']+=1
        return src

    def consume(self,layer,device):
        # No second CPU -> CUDA copy. Resolve exactly the queue-owned bytes.
        from comfy.ops import resolve_cast_module_with_vbar
        src=self.pending.pop(layer)
        if src.key!=_key(layer,device):
            raise RuntimeError('W4 adapter changed during an in-flight transfer')
        w,b=resolve_cast_module_with_vbar(src,layer.weight.dtype,device,torch.float32,torch.float32,True)
        self.count['hit']+=1
        self.count['uploaded']+=src._pins['weights']['pin'].numel()
        return w,b

    def remember(self,layer,device,w,b):
        from comfy.quant_ops import QuantizedTensor
        from comfy.memory_management import vram_aligned_size,interpret_gathered_like
        p=getattr(layer,'_prefetch',None)
        if (self.remaining<2 or self.stopped or self.step<1 or layer in self.slots
                or b is not None or not isinstance(w,QuantizedTensor) or not isinstance(p,dict)
                or p.get('signature',1) is not None or p.get('resident') is not False
                or getattr(layer,'_v_signature',1) is not None):
            return
        try:
            key=_key(layer,device)
            prev=self.previous.get(layer)
            self.previous[layer]=(self.step,key)
            if prev!=(self.step-1,key):
                self.count['observe']+=1
                return
            size=vram_aligned_size(w)
            if (self.count['bytes']+size>self.budget or size!=vram_aligned_size(layer.weight)
                    or size<=0 or w.__tensor_flatten__()!=layer.weight.__tensor_flatten__()):
                self.count['declined']+=1
                return
            buf=torch.empty(size,device='cpu',dtype=torch.uint8,pin_memory=True)
            host=interpret_gathered_like([layer.weight],buf)[0]
            fields=host.__tensor_flatten__()[0]
            parts=[(getattr(host,n),getattr(w,n)) for n in fields]
            if not all(dst.dtype==src.dtype and dst.shape==src.shape for dst,src in parts):
                return
        except (MemoryError,RuntimeError,AttributeError,KeyError,TypeError,IndexError,ValueError,OverflowError):
            self.count['allocation_fallback']+=1
            self.budget=0
            return
        # Padding in the gathered format is not part of the weight.
        for dst,src in parts:
            dst.copy_(src,non_blocking=True)
        done=torch.cuda.Event()
        done.record(torch.cuda.current_stream(device))
        self.slots[layer]=(key,buf,host,done)
        self.count['store']+=1
        self.count['bytes']+=size

@lru_cache(maxsize=8)
def _compatible(fn):
    # The short no-replacement branch below mirrors the installed MiniMax loop.
    # New Comfy implementations must first pass the same queue/lifetime review.
    from comfy.ldm.minimax.model import MiniMaxH3Model
    from comfy import ops,model_prefetch
    if fn is not MiniMaxH3Model._run_blocks:
        return False
    try:
        for f,expected in (
                (fn,'899b9f5999c4fb2532853d2bb74904f179e96c36c51bacbb9393d668384d552f'),
                (ops.cast_modules_with_vbar,'3b4760d8307eba178d8688528e3461e51ae1f9f69ffc3263164d08ae1faafbfb'),
                (model_prefetch.prefetch_queue_pop,'227909dd83a4ae92fdb6ae575ceb6915767321e18c3011eb2cd7887dd036e7be')):
            node=ast.parse(textwrap.dedent(inspect.getsource(f))).body[0]
            if hashlib.sha256(ast.dump(node).encode()).hexdigest()!=expected:
                return False
        return callable(ops.vbar_above_watermark)
    except (OSError,AttributeError,SyntaxError,TypeError):
        return False

def install(patched,diffusion):
    name='diffusion_model._run_blocks'
    if not hasattr(diffusion,'_run_blocks'):
        return
    original=patched.get_model_object(name)
    if (name in patched.object_patches or not isinstance(original,types.MethodType)
            or original.__self__ is not diffusion
            or not _compatible(original.__func__)):
        return
    def run(self,h,t_emb,mod_segments,layout,transformer_options):
        from .image_reference import SESSION
        from .image_w4_decode import _active
        ref=SESSION.get()
        opts=transformer_options
        if (not ENABLED.get() or ref is None or ref.reason or _active.get() is None
                or torch.is_grad_enabled() or not h.is_cuda or h.dtype!=torch.float32
                or not opts.get('prefetch_dynamic_vbars') or opts.get('patches_replace',{}).get('dit')
                or torch.cuda.is_current_stream_capturing()):
            return original(h,t_emb,mod_segments,layout,opts)
        if not hasattr(ref,'direct'):
            ref.direct=Session()
        state=ref.direct
        if not state.enter(ref.step+1,len(ref.seq)):
            return original(h,t_emb,mod_segments,layout,opts)
        token=ACTIVE.set(state)
        try:
            if not state.slots:
                return original(h,t_emb,mod_segments,layout,opts)
            from comfy import model_prefetch as mp
            from comfy.ldm.minimax.model import rope_rotation_table
            device=h.device
            rope=rope_rotation_table(self.rope_freqs(layout.position_ids,device),h.dtype)
            roots=[_Root(block,state,opts,device) for block in self.blocks]
            queue=mp.make_prefetch_queue(roots,device,opts)
            for i,block in enumerate(self.blocks):
                mp.prefetch_queue_pop(queue,device,block,malloc_scope='block')
                opts['block_index']=i
                h=block(h,t_emb,mod_segments,rope,transformer_options=opts)
            mp.prefetch_queue_pop(queue,device,None,malloc_scope='block')
            return h
        finally:
            ACTIVE.reset(token)
    patched.add_object_patch(name,types.MethodType(run,diffusion))
