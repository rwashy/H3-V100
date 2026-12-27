"""Deferred CSR for long SM70 SOL. The global 160-row ranking is invariant."""
import math
from typing import NamedTuple
import torch
from . import route_pack
from .tile_bias import prepare_moments

SCORE_HEADS = 8
STAT_HEADS = 14

class Plan(NamedTuple):
    wk: torch.Tensor
    wv: torch.Tensor
    counts: torch.Tensor
    bits: torch.Tensor
    bias: torch.Tensor
    moments: tuple
    upper: int

def eligible(b, n, h):
    return (b.compact_pack and b.session.tile_bias
            and 0 < h <= 56 and b.session.budget in (.0625, .25, .3125, .34375)
            and math.ceil(n/64) <= 32768 and not torch.is_grad_enabled()
            and not torch.cuda.is_current_stream_capturing())

def upper(video, budget, target):
    # Keep the original allocation for existing modes. At very low budgets
    # reserve content-selected keys even on the lower-cost query rows.
    extra = .125 if budget >= .20 else budget * .25
    return min(video, math.ceil((budget+extra)*video), 2*target-3)

def geometry(n, prefix, budget):
    blocks, p = math.ceil(n/64), math.ceil(prefix/64)
    video = blocks-p
    target = math.ceil(video*budget)
    hi = p+upper(video, budget, target)
    return blocks,p,hi,p+target

def split_anchor(n,h,prefix,token_major):
    # Smaller reductions can change summation order with different head widths.
    return token_major and h==56 and n-prefix>=131072

def workspace(n,h,prefix,budget,rows,probe,token_major=False):
    blocks,p,hi,_ = geometry(n,prefix,budget)
    active = min(blocks-p,route_pack.RANK_ROWS)
    bits = h*blocks*(4*math.ceil(blocks/32)+4)
    scores = min(h,SCORE_HEADS)
    stats = min(h,STAT_HEADS)
    # FP32 Q/K centroids and risk, narrow orders, one score slab. Odd
    # groups may need a single global emission for the median row.
    select = bits+blocks*h*1088+2*h*active*hi+max(
        32*scores*active*blocks, 8*h*active*hi if h%2 else 0)
    live = bits+blocks*h*1040
    prepare = live+stats*blocks*2688
    anchor = (stats if split_anchor(n,h,prefix,token_major) else h)*blocks*5120
    indices = 4*h*(hi*rows+blocks+1)
    read = live+indices+max(bits,h*(rows*64*260+12*rows*blocks),
                            h*rows*64*1028 if probe else 0)
    return 256*2**20+max(anchor,select,prepare,read)

def _piece(qc,kc,rk,lengths,keys,start,stop,p,hi,lo):
    a = (qc[:,:,start:stop] @ kc.transpose(-1,-2))/math.sqrt(128)
    av = a[...,p:]
    score = (a-av.mean(-1,keepdim=True))/av.std(-1,keepdim=True,unbiased=False).clamp_min(1e-8)+.15*rk.unsqueeze(2)
    from ...native.volta_fast import top
    order = top(score,hi,p,start)
    if order is None:
        qs = torch.arange(start,stop,device=keys.device)
        forced = (keys<p) | ((keys-qs[:,None]).abs()<=1)
        order = score.masked_fill(forced,float('inf')).topk(hi,sorted=True).indices
    gain = (a+lengths).softmax(-1).gather(-1,order[...,lo:]).sum(-1)
    return order.short(),gain

def _rank(qc,kc,rk,lengths,keys,start,stop,p,hi,avg,packed):
    h = qc.size(1)
    lo = 2*avg-hi
    slices = [slice(i,min(h,i+SCORE_HEADS)) for i in range(0,h,SCORE_HEADS)]
    pieces = [_piece(qc[:,sl],kc[:,sl],rk[:,sl],lengths,keys,start,stop,p,hi,lo) for sl in slices]
    gain = torch.cat([v for _,v in pieces],1)
    ranked = gain.flatten().argsort(descending=True,stable=True)
    high = torch.zeros_like(gain,dtype=torch.bool)
    high.flatten()[ranked[:ranked.numel()//2]] = True
    if ranked.numel()%2:
        # The one middle row belongs to the whole ranking, not a head group.
        full = ranked.new_empty((1,h,stop-start,hi))
        for sl,(order,_) in zip(slices,pieces):
            full[:,sl].copy_(order)
        route_pack.emit(full,high,ranked,packed,start,lo,avg)
        return
    bits,counts = packed
    for sl,(order,_) in zip(slices,pieces):
        part = bits[:,sl],counts.view(h,-1)[sl].flatten()
        # The emitter only indexes the median when the row count is odd.
        route_pack.emit(order.long(),high[:,sl],ranked[:order.size(1)*(stop-start)],part,start,lo,avg)

def _select(fixed,q,k,v,blocks,p,hi,avg):
    qc,kc,vc,risk = fixed.prepare(q,k,v)
    del vc
    keys = torch.arange(blocks,device=q.device)
    lengths = (q.size(2)-keys*64).clamp(0,64).log()
    packed = route_pack.buffers(q,blocks)
    ref = risk[:,:,p:]
    rk = (risk-ref.mean(-1,keepdim=True))/ref.std(-1,keepdim=True,unbiased=False).clamp_min(1e-8)
    for start in range(p,blocks,route_pack.RANK_ROWS):
        _rank(qc,kc,rk,lengths,keys,start,min(start+route_pack.RANK_ROWS,blocks),p,hi,avg,packed)
    return packed

def build(fixed,spark,q,k,v,prefix,budget):
    blocks,p,hi,avg = geometry(q.size(2),prefix,budget)
    h = q.size(1)
    slices = [slice(i,min(h,i+STAT_HEADS)) for i in range(0,h,STAT_HEADS)]
    if not split_anchor(q.size(2),h,prefix,not q.is_contiguous()):
        anchor = q[:,:,prefix:].mean(2,dtype=torch.float32).contiguous()
    else:
        anchor = torch.cat([q[:,sl,prefix:].mean(2,dtype=torch.float32).contiguous() for sl in slices],1)
    bits,counts = _select(fixed,q,k,v,blocks,p,hi,avg)
    store = None
    for sl in slices:
        stats = spark.prepare(q[:,sl],k[:,sl],v[:,sl],anchor[:,sl],True)
        qm,km = prepare_moments(stats[4],stats[5],128)
        parts = (*stats[:3],qm,km.transpose(-1,-2))
        if store is None:
            store = [t.new_empty(1,h,*t.shape[2:]) for t in parts]
        for dst,t in zip(store,parts):
            dst[:,sl].copy_(t)
        del parts,stats,t,qm,km
    wk,wv,bias,qm,km = store
    return Plan(wk,wv,counts,bits,bias,(qm,km.transpose(-1,-2)),hi)

def expand(plan,start,count):
    wk,wv,counts,bits,bias,moments,hi = plan
    h,blocks = bits.shape[1:3]
    if start<0 or count<=0 or start+count>blocks:
        raise ValueError('Invalid SOL readout range')
    # The existing CSR kernel uses global row numbers. Retain those numbers
    # but make rows outside this read empty, including their bitmap words.
    sl = slice(start,start+count)
    local = torch.zeros_like(bits)
    local[:,:,sl].copy_(bits[:,:,sl])
    sizes = torch.zeros_like(counts)
    sizes.view(h,blocks)[:,sl].copy_(counts.view(h,blocks)[:,sl])
    row,off,_ = route_pack.finish(((local,sizes),h*count*hi))
    return wk,wv,row,off,bits,bias,moments
