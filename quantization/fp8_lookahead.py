"""Bounded FP8 transfers. The next QKV can borrow the current stage after FC2."""
from contextvars import ContextVar
from dataclasses import replace
import torch
import weakref
from ..memory.fast_stage import Stage
from .fp8_pages import ACTIVE, _identity
from . import fp8_overlap
from .weight_profile import FP8_E4M3_PROFILE,weight_profile_from_options

PENDING=ContextVar('h3_pending_fp8',default=None)

def _key(layer):
    w=layer.weight
    return id(w),_identity(w._qdata),_identity(w._params.scale),id(layer._v)

def begin(block,x,opts):
    state=ACTIVE.get()
    if (state is None or PENDING.get() is not None or not x.is_cuda
            or weight_profile_from_options(opts)!=FP8_E4M3_PROFILE or torch.is_grad_enabled()
            or opts.get('prefetch_dynamic_vbars') or opts.get('v100_h3_token_refiner_attention')
            or opts.get('v100_h3_image_no_audio') or x.device.index!=torch.cuda.current_device()
            or torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(x.device)!=(7,0)):
        return None
    try:
        from comfy import model_management as mm,model_prefetch as mp
        from comfy.ops import vbar_above_watermark
        from comfy.memory_management import vram_aligned_size
        from .lora_precision import _policy
        if mm.NUM_STREAMS!=0 or not callable(getattr(mp,'pause_malloc_graph',None)):return None
        if getattr(block.mlp.fc2,'_pin_state',{}).get('fast_disk'):
            if mm.DISABLE_PINNED_MEMORY:return None
            stage=Stage(block,x,opts,state)
            try:
                if stage.plan(block,x,state,mp):return PENDING.set(stage)
            except torch.cuda.OutOfMemoryError:
                state.stats['stage_oom']+=1
            return None
        from .fp8_host_hint import start
        start(block,x.device,opts,state,_policy)
        choices=[]
        for layer,dtype in [(block.attn.out_proj,torch.float32),(block.mlp.fc2,torch.float16)]:
            if (not vbar_above_watermark(layer) or hasattr(layer,'_prefetch')
                    or _policy(layer,dtype,x.device,opts)!='pinned'
                    or layer._pin_state['writable'] or layer._pin_state['fast_disk']
                    or layer.weight_lowvram_function.prepared_patches is not None):
                continue
            pin=getattr(layer,'_pins',{}).get('weights',{})
            buf=pin.get('pin')
            if (not pin.get('registered') or pin.get('dirty') or not isinstance(buf,torch.Tensor)
                    or buf.ndim!=1 or buf.dtype!=torch.uint8 or not buf.is_contiguous()
                    or buf.device.type!='cpu' or buf.numel()!=vram_aligned_size([layer.weight,None])):
                continue
            choices.append((layer,dtype,buf,_key(layer)))
        if not choices:
            if state.overlap is not None:state.overlap.incoming=None
            return None
        free,total=torch.cuda.mem_get_info(x.device)
        stage=sum(item[2].nbytes for item in choices)
        ticket=None
        if len(choices)==2 and stage<=160<<20:
            ticket=fp8_overlap.plan(state,block,x,opts,free,total,stage)
        elif state.overlap is not None:
            state.overlap.incoming=None
        credit=stage if ticket is not None and ticket.slab is not None else 0
        available=min(160<<20,free+credit-max(704<<20,x.numel()*x.element_size()*3))
        selected=[]
        for item in choices:
            if item[2].numel()<=available:
                selected.append(item)
                available-=item[2].numel()
        if not selected:
            state.stats['stage_pressure']+=1
            return None
    except (AttributeError,KeyError,ImportError,TypeError,ValueError):
        return None
    try:
        with mp.pause_malloc_graph():
            if getattr(state,'stream',None) is None:
                state.stream=torch.cuda.Stream(device=x.device)
            stream=state.stream
            if stream.device!=x.device:return None
            ready=torch.cuda.Event()
            if ticket is not None and len(selected)==2:
                pending=fp8_overlap.allocate(ticket,selected)
            else:
                ticket=None
                pending={layer:(key,dtype,buf,torch.empty_like(buf,device=x.device)) for layer,dtype,buf,key in selected}
    except torch.cuda.OutOfMemoryError:
        state.stats['stage_oom']+=1
        return None
    main=torch.cuda.current_stream(x.device)
    stream.wait_stream(main)
    return PENDING.set([pending,ready,main,None,block.attn.qkv_proj,ticket])

def drain():
    ctx=PENDING.get()
    if isinstance(ctx,Stage):ctx.fence()

def launch(linear,stack=None):
    ctx=PENDING.get()
    if ctx is None:return
    if isinstance(ctx,Stage):return ctx.launch(linear,stack)
    if ctx[4] is None and not ctx[0] and ctx[5] is not None:
        fp8_overlap.send(ctx[5],linear,ACTIVE.get())
        return
    if ctx[4] is not linear:return
    pending,ready,main=ctx[:3]
    state=ACTIVE.get()
    stream=state.stream
    if torch.cuda.current_stream(main.device)!=main:return
    # The QKV cast may have changed host pin ownership.
    for layer,(_,_,buf,_) in list(pending.items()):
        pin=getattr(layer,'_pins',{}).get('weights',{})
        if pin.get('pin') is not buf or not pin.get('registered') or pin.get('dirty'):
            del pending[layer]
    try:
        if ctx[5] is not None and ctx[5].source is ctx[5].slab:
            stream.wait_stream(main)
        if ctx[5] is not None:
            ctx[5].source=None
        with torch.cuda.stream(stream):
            for _,_,buf,dst in pending.values():dst.copy_(buf,non_blocking=True)
            ready.record()
    except BaseException:
        stream.synchronize()
        raise
    state.stats['queued']+=len(pending)
    ctx[4]=None

def end(token):
    if token is None:return
    ctx=PENDING.get()
    PENDING.reset(token)
    if isinstance(ctx,Stage):return ctx.close()
    fp8_overlap.finish(ctx[5])
    if ctx[4] is not None:return
    if not ctx[1].query():ctx[1].synchronize()
    ACTIVE.get().stats['unused']+=len(ctx[0])

def take(layer,device,dtype,*,share=False):
    ctx=PENDING.get()
    if isinstance(ctx,Stage):return ctx.take(layer,device,dtype,share)
    if ctx is not None and ctx[4] is layer and ctx[5] is not None:
        return fp8_overlap.consume(ctx[5],layer,device,dtype)
    if ctx is None or layer not in ctx[0]:return None
    if ctx[4] is not None:
        # Some head-split paths consume the readout before the QKV cast.
        # Cancel only its unsubmitted copy, leaving FC2 and the relay intact.
        del ctx[0][layer]
        ACTIVE.get().stats['early_cancel']+=1
        return None
    from comfy.memory_management import interpret_gathered_like
    from .lora_precision import _from_source,_UnsupportedSource
    key,expected,host,raw=ctx[0].pop(layer)
    if not ctx[1].query():
        ACTIVE.get().stats['wait']+=1
        ctx[2].wait_event(ctx[1])
    if (expected!=dtype or raw.device!=device or ctx[2]!=torch.cuda.current_stream(device)
            or key!=_key(layer) or hasattr(layer,'_prefetch')
            or layer.weight_lowvram_function.prepared_patches is not None):
        return None
    try:
        src=interpret_gathered_like([layer.weight,None],raw)[0]
        if share:
            from .fp8_readout_reuse import staged
            result=staged(layer,src,device)
        else:
            result=_from_source(layer,device,dtype,source=src)
    except (_UnsupportedSource,torch.cuda.OutOfMemoryError):
        return None
    if dtype==torch.float32 and not share:ctx[3]=(weakref.ref(result),src._qdata)
    ACTIVE.get().stats['taken_'+str(dtype)]+=1
    return result

def bind(dense,host):
    if hasattr(dense,'_h3_readout'):
        from .fp8_readout_reuse import bind as reuse
        return reuse(dense,host)
    ctx=PENDING.get()
    if ctx is None or isinstance(ctx,Stage) or ctx[3] is None or ctx[3][0]() is not dense:return host
    _,src=ctx[3]
    ctx[3]=None
    if src.shape!=host.base.shape or src.dtype!=host.base.dtype:return host
    ACTIVE.get().stats['shared_readout']+=1
    return replace(host,base=src)
