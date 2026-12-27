"""Return peer heads and project both shards, still separately, on the primary."""
from dataclasses import dataclass,replace
import torch
from . import fp8_output_projection as fp
from .fp8_pages import ACTIVE

@dataclass(frozen=True)
class Request:
    width:int

@dataclass(frozen=True)
class Return:
    width:int
    weight:fp.Prepared
    audio:tuple=()

def plan(weight,scale,first,last,width,opts,rows):
    state=ACTIVE.get()
    if (state is None or not isinstance(scale,fp.MergedScale) or not isinstance(scale.factors,fp.HostFactors)
            or not opts.get('v100_h3_head_return',True) or width!=128 or rows<4096
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled()):return None
    item=getattr(weight,'_h3_readout',None)
    if item is None:return None
    raw,(up,down),left,right=item
    h=scale.factors
    if (raw.shape!=weight.shape or raw.device!=weight.device or raw.dtype!=h.base.dtype
            or up is not h.up or down is not h.down or last*width!=weight.size(1)
            or not 0<(last-first)*width<=weight.size(0) or first*width>weight.size(0)):
        return None
    need=fp._prepare_bytes(weight.numel(),True,True)
    if torch.cuda.mem_get_info(weight.device)[0]<need:
        state.stats['relay_pressure']+=1
        return None
    cols=slice(first*width,last*width)
    return replace(scale,factors=replace(h,base=raw[:,cols],up=left,down=right[:,cols]))

def prepare(out0,source,left,local,submit):
    state=ACTIVE.get()
    try:
        primary=fp.prepare(out0,left)
        peer=fp.prepare(source,local)
        if not all(isinstance(p,fp.Prepared) and p.adapter is not None for p in (primary,peer)):
            state.stats['relay_verify_fallback']+=1
            return None
    except torch.cuda.OutOfMemoryError:
        state.stats['relay_oom']+=1
        return None
    primary.relay=Return(out0.size(1),peer)
    secondary=submit(Request(source.size(1))).result()
    state.stats['relay_layers']+=1
    return primary,secondary

def project(layout,view,start):
    state=ACTIVE.get()
    if state is not None:
        state.stats['relay_'+str(view.dtype)]+=1
        state.stats['relay_bytes']+=view.nbytes
    # Video-only intervals retain the original FP16 input. Mixed ranges
    # contain FP32 audio overwrites. Use the original absolute row boundaries.
    return fp.project(view,layout.weight,start,layout.audio,half_source=True)
