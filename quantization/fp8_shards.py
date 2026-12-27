"""Sampler-local, expendable secondary QKV tails. No change to head admission."""
import torch
from .fp8_pages import ACTIVE, _identity
from .weight_profile import FP8_E4M3_PROFILE
from . import fp8_peer

MiB=1<<20
HEAD_BYTES=3*128*5376*2

def _workspace_guard(total):
    return max(1024*MiB,total//16)

def capacity(total, free, reserve, current):
    # No credit for inactive allocator pages. Leave the plan's workspace,
    # driver reserve and extra room for a new split or a different process.
    return max(0,min(total*3//8,current+free-reserve-_workspace_guard(total)))

def identity(layer):
    patch=getattr(layer,'weight_lowvram_function',None)
    if patch is None:return (None,)
    entries=patch.patches[patch.key]
    keys=[]
    for strength,op,model,offset,fn in entries:
        if offset is not None or fn is not None or not isinstance(strength,(float,int)) or model!=1:return None
        up,down,alpha,mid,dora,reshape=op.weights
        if (any(t is not None for t in (mid,dora,reshape))
                or not isinstance(alpha,(float,int,type(None)))):return None
        keys.append((strength,alpha,id(op),_identity(up),_identity(down)))
    return (id(patch),patch.key,tuple(keys))

class Cache:
    def __init__(self,device,executor,stats):
        self.device=device
        self.executor=executor
        self.stats=stats
        self.entries={}
        self.storage={}
        self.used=self.floor=0

    def owner(self,f,*args):
        if self.executor is None:return f(*args)
        from ..attention.graph_attention import _secondary_worker
        return self.executor.submit(_secondary_worker,f,*args).result()

    def _drop(self,keys,trim):
        with torch.cuda.device(self.device):
            for k in keys:self.storage.pop(k,None)
            if trim:torch.cuda.empty_cache()

    def drop(self,keys,trim=False):
        if not keys:return
        self.owner(self._drop,keys,trim)
        for k in keys:self.used-=self.entries.pop(k)[0]*HEAD_BYTES
        self.stats['shard_bytes']=self.used

    def clear(self,trim=False):
        self.drop(list(self.entries),trim)

    def trim(self,limit):
        if self.used<=limit:return
        # Fixed working set under pressure, not a layer-by-layer LRU sweep.
        size=self.used
        keys=[]
        for key in reversed(self.entries):
            keys.append(key)
            size-=self.entries[key][0]*HEAD_BYTES
            if size<=limit:break
        self.stats['shard_evicted']+=len(keys)
        self.drop(keys,True)

def guard(acquiring=False):
    state=ACTIVE.get()
    cache=getattr(state,'shards',None)
    if cache is not None and cache.used:
        free,total=torch.cuda.mem_get_info(cache.device)
        # Between graph layers the allocator may still hold QKV. Defer the
        # ordinary floor check until actual reacquisition, never grant credit
        # on the strength of a previous layer. Emergency pressure still wins.
        if acquiring and cache.executor is not None and free>=max(total//10,1024*MiB):
            return
        if free<cache.floor+512*MiB:
            cache.trim(capacity(total,free,cache.floor,cache.used))

def release():
    cache=getattr(ACTIVE.get(),'shards',None)
    if cache is not None:cache.clear(True)

def release_for_workspace(shortfall=0,total=0):
    cache=getattr(ACTIVE.get(),'shards',None)
    if cache is None or not cache.used:return False
    cache.stats['shard_workspace_pressure']+=1
    # Pay the same reserve the next request will require, without assuming
    # input staging can be reused. Risk an extra check only when we expect
    # to keep at least one reserve's worth of transfers. Unknown OOMs and
    # small working sets take the original full release.
    extra=_workspace_guard(total)
    target=shortfall+extra
    if shortfall>0 and cache.used-target>=extra:
        cache.trim(cache.used-target)
        cache.stats['shard_partial_trim']+=1
    else:
        cache.trim(0)
    return True

def remaining(plan,total,qkv_bytes,input_bytes):
    # Only live, worker-owned buffers can pay a charge. Even when streaming
    # replaces full staging, leave the next full-input plan 256 MiB extra.
    extra=_workspace_guard(total)
    paid=qkv_bytes+min(input_bytes,extra-256*MiB)
    return plan.secondary_reserve_bytes+max(0,plan.secondary_required_bytes-paid)

def request(layer,weight,heads,device,options,plan,executor=None,workspace=(0,0)):
    state=ACTIVE.get()
    if (state is None or plan is None or not options.get('v100_h3_qkv_resident',True)
            or options.get('v100_h3_weight_profile')!=FP8_E4M3_PROFILE
            or weight.shape!=(21504,5376) or weight.dtype!=torch.float16
            or not weight.is_contiguous() or not 0<heads<=56
            or not weight.is_cuda or torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing()
            or torch.cuda.get_device_capability(weight.device)!=(7,0)):return None
    sigmas=options.get('sample_sigmas')
    if sigmas is not None and getattr(sigmas,'ndim',0)==1 and len(sigmas)<=2:
        state.stats['shard_one_step']+=1
        return None
    cache=state.shards
    if cache is None or cache.device!=device or cache.executor is not executor:
        if cache is not None:cache.clear(True)
        state.shards=cache=Cache(device,executor,state.stats)
    stats=state.stats
    cache.floor=plan.secondary_required_bytes+plan.secondary_reserve_bytes
    free,total=torch.cuda.mem_get_info(device)
    stats['shard_min_free_mib']=min(stats.get('shard_min_free_mib',total//MiB),free//MiB)
    floor=remaining(plan,total,*workspace) if executor is not None else cache.floor
    limit=capacity(total,free,floor,cache.used)
    cache.trim(limit)
    old=cache.entries.get(layer)
    previous=0 if old is None else old[0]
    room=cache.used+(heads-previous)*HEAD_BYTES<=limit
    if not room and not previous:
        stats['shard_no_room']+=1
        return None
    try:
        key=identity(layer)
        if key is None or torch.cuda.mem_get_info(weight.device)[0]<64*MiB:return None
        # Recheck the actual merged FP16 bits every time, including inference
        # tensors without a version counter. One signature also spans re-splits.
        words=fp8_peer.signature(weight.view(torch.float32))
        if words is None:return None
    except (AttributeError,TypeError,KeyError,ValueError,torch.cuda.OutOfMemoryError):
        stats['shard_unsupported']+=1
        return None
    stats['shard_check_bytes']+=words.nbytes
    if old is not None and (key!=old[1] or not torch.equal(words,old[2])):
        stats['shard_invalid']+=1
        cache.drop([layer])
        previous=0
    if not previous:
        stats['shard_miss']+=1
    else:
        stats['shard_hit' if previous==heads else 'shard_shrink' if previous>heads else 'shard_grow']+=1
        stats['shard_saved']+=min(heads,previous)*HEAD_BYTES
    return Access(cache,layer,heads,previous,(heads,key,words),room)

class Access:
    def __init__(self,cache,layer,heads,previous,meta,room):
        self.cache,self.layer,self.heads,self.previous=cache,layer,heads,previous
        self.meta,self.room=meta,room

    def missing(self,weight):
        if self.heads<=self.previous:return None
        if self.heads==56 and not self.previous:return weight
        from ..multigpu.dual_attention import qkv_head_rows
        return qkv_head_rows(weight,56-self.heads,56-self.previous,56,128)

    def combine(self,new):
        # Run on the tensor owner. Never return a strided GEMM operand.
        c=self.cache
        with torch.cuda.device(c.device):
            if not self.previous:out=new
            else:
                tail=c.storage[self.layer]
                if self.previous==self.heads:return tail
                groups=tail.view(3,-1,5376)
                if self.previous>self.heads:
                    out=groups[:,-self.heads*128:].contiguous().view(-1,5376)
                else:
                    out=torch.cat((new.view(3,-1,5376),groups),1).view(-1,5376)
            if self.room and self.heads>self.previous:
                c.storage[self.layer]=out
                c.entries[self.layer]=self.meta
                c.used+=(self.heads-self.previous)*HEAD_BYTES
                c.stats['shard_bytes']=c.used
                c.stats['shard_peak']=max(c.stats['shard_peak'],c.used)
            return out

    def attach(self,actor):
        actor.items['qkv_weight']=self.combine(actor.items.pop('qkv_weight',None))
