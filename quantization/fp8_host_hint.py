"""Bring the current layer's read-only FC1 LoRA pages into the CPU working set.

No weight is cached. The Comfy patch and its normal cast are still the only
source of truth. The worker owns ordinary CPU views and never enters CUDA.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from ..memory import host_budget

def _touch(sources):
    for a in sources:
        np.bitwise_xor.reduce(a[::4096])
        int(a[-1])

def start(block,device,options,state,policy):
    if not options.get('v100_h3_fc1_read_ahead',True):return
    layer=block.mlp.fc1
    if layer in state.host_hints:return
    state.host_hints.add(layer)
    try:
        from comfy import model_management as mm
        from .fp8_fusion import eligible
        if (hasattr(layer,'_prefetch') or policy(layer,torch.float16,device,options)!='pinned'
                or layer._pin_state['writable'] or layer._pin_state['fast_disk']
                or mm.DISABLE_PINNED_MEMORY):return
        patch=layer.weight_lowvram_function
        pins=getattr(patch,'_pins',None) or {}
        if any(pins.get(name,{}).get('pin') is not None for name in ('patches','patches-loaded')):return
        values=eligible(patch)
        if values is None:return
        u,d,_=values
        if not (u.is_contiguous() and d.is_contiguous() and 1<<20<=u.nbytes+d.nbytes<=32<<20
                and not u.is_neg() and not d.is_neg()
                and host_budget.allow_optional(64<<20)):
            return
        views=tuple(t.detach().view(torch.uint8).view(-1).numpy() for t in (u,d))
        if state.host_worker is None:
            state.host_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='h3-fc1')
        if state.host_job is not None:return
        state.host_job=state.host_worker.submit(_touch,views)
        state.stats['fc1_hints']+=1
    except (ImportError,RuntimeError,ValueError,MemoryError,AttributeError,KeyError,TypeError):
        state.stats['fc1_hint_skip']+=1

def finish(state):
    job=state.host_job
    if job is None:return
    state.host_job=None
    if job.done():state.stats['fc1_hint_ready']+=1
    try:
        job.result()
    except Exception:
        state.stats['fc1_hint_fail']+=1
