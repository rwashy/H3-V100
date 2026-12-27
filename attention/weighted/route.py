"""64-token mixed exact/weighted video blocks on the owning Volta device."""
import math
from functools import lru_cache
from pathlib import Path
import torch
from . import route_pack
from . import thin
from .tile_bias import prepare_moments, range_log_bias, tile_operator

RANK_ROWS = route_pack.RANK_ROWS

@lru_cache(maxsize=1)
def operators():
    folder = Path(__file__).resolve().parents[2] / "native"
    names = (("h3_sol_fixed_lab","prepare"),("h3_sol_static_lab","sol_pack_route_csr"),
             ("h3_spark_strided_lab","prepare"))
    for lib, op in names:
        if not hasattr(getattr(torch.ops,lib),op):
            torch.ops.load_library(str(folder / (lib.removesuffix("_lab")+".dll")))
    result = tuple(getattr(torch.ops,lib) for lib,_ in names)
    for ops, (_, op) in zip(result, names):
        getattr(ops, op)
    getattr(result[1], "sol_pack_route_bitmask")
    return result

def _select_mask(fixed, q, k, v, prefix, budget, *, compact=False):
    # Keep scores, centroids and mask views local to this phase. In particular
    # the last slice must not retain the bool mask during Spark preparation.
    qc,kc,vc,risk = fixed.prepare(q,k,v)
    del vc
    n, h = q.size(2), q.size(1)
    blocks, p = math.ceil(n/64), math.ceil(prefix/64)
    video = blocks-p
    target = math.ceil(budget*video)
    hi = p+thin.upper(video,budget,target)
    lo = 2*(p+target)-hi
    keys = torch.arange(blocks,device=q.device)
    lengths = (n-keys*64).clamp(0,64).log()
    if compact:
        packed = route_pack.buffers(q, blocks)
    else:
        mask = torch.zeros(1,h,blocks,blocks,device=q.device,dtype=torch.bool)
    reference = risk[:,:,p:]
    rk = (risk-reference.mean(-1,keepdim=True))/reference.std(-1,keepdim=True,unbiased=False).clamp_min(1e-8)
    for start in range(p,blocks,RANK_ROWS):
        stop = min(blocks,start+RANK_ROWS)
        a = (qc[:,:,start:stop] @ kc.transpose(-1,-2))/math.sqrt(128)
        av = a[...,p:]
        score = (a-av.mean(-1,keepdim=True))/av.std(-1,keepdim=True,unbiased=False).clamp_min(1e-8)+.15*rk.unsqueeze(2)
        order = None
        if compact:
            from ...native.volta_fast import top
            order = top(score,hi,p,start)
        if order is None:
            queries = torch.arange(start,stop,device=q.device)
            forced = (keys<p) | ((keys-queries[:,None]).abs()<=1)
            order = score.masked_fill(forced,float("inf")).topk(hi,sorted=True).indices
        gain = (a+lengths).softmax(-1).gather(-1,order[...,lo:]).sum(-1)
        ranked = gain.flatten().argsort(descending=True,stable=True)
        high = torch.zeros_like(gain,dtype=torch.bool)
        high.flatten()[ranked[:ranked.numel()//2]]=True
        if compact:
            route_pack.emit(order, high, ranked, packed, start, lo, p+target)
            del a, av, score, order
            continue
        active = mask[:,:,start:stop]
        active.scatter_(-1,order[...,lo:],high[...,None].expand_as(order[...,lo:]))
        active.scatter_(-1,order[...,:lo],True)
        if ranked.numel()%2:  # middle row takes exactly the mean budget
            middle = ranked[ranked.numel()//2:ranked.numel()//2+1]
            view = active[0]
            head, row = middle//(stop-start),middle%(stop-start)
            extra = order[0,head,row,lo:p+target]
            view[head[:,None],row[:,None],extra] = True
        del a, av, score, order
    if compact:
        # Every high/low pair sums to twice the average. A lone middle
        # row receives the average, so no host read of the final count.
        return packed, h*video*(p+target)
    return mask


def make_route(q,k,v,prefix,budget,*,tile_bias=True,deferred=False):
    if not tile_bias:
        raise ValueError("Weighted SOL requires Spark tile correction")
    fixed, static, spark = operators()
    if deferred:
        return thin.build(fixed,spark,q,k,v,prefix,budget)
    compact = (q.is_cuda and q.size(0)==1 and q.size(-1)==128 and q.dtype==torch.float16
               and route_pack.available(q.size(2), q.size(1), prefix, budget, q.device))
    # Do not let the FP32 reduction workspace overlap a full mask or CSR.
    anchor = q[:,:,prefix:].mean(2,dtype=torch.float32).contiguous()
    selected = _select_mask(fixed, q, k, v, prefix, budget, compact=compact)
    if not compact:
        row,off = static.sol_pack_route_csr(selected,64,0)
        bitmap = static.sol_pack_route_bitmask(selected)
        del selected
    stats = spark.prepare(q,k,v,anchor,tile_bias)
    wk,wv,bias = stats[:3]
    moments = prepare_moments(stats[4],stats[5],q.size(-1))
    del stats, anchor
    if compact:
        row,off,bitmap = route_pack.finish(selected)
    return wk,wv,row,off,bitmap,bias,moments

def run_weighted_range(q,k,v,prepared,scale,prefix,start,count):
    if isinstance(prepared,thin.Plan):
        prepared = thin.expand(prepared,start,count)
    values,moments=prepared[:6],prepared[6]
    bias=range_log_bias(moments,values[-1],start,count)
    return tile_operator()(q,k,v,*values,bias,scale,prefix,start,count)

