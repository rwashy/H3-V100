"""Sampler-local, expendable secondary QKV tails. No change to head admission."""
import torch
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace
from .fp8_pages import ACTIVE, _identity
from .weight_profile import FP8_E4M3_PROFILE, INT8_CONVROT_PROFILE
from . import fp8_peer

MiB=1<<20
HEAD_BYTES=3*128*5376*2
_INT8 = ContextVar('h3_int8_qkv_shards', default=None)

@contextmanager
def int8_scope():
    # Separate from both FP8 page ownership and the one-forward INT8 pipe.
    state = SimpleNamespace(shards=None, stats=Counter())
    token = _INT8.set(state)
    try:
        yield state
    finally:
        _INT8.reset(token)
        if state.shards is not None:
            state.shards.clear(True)
            state.shards = None

def _state():
    return _INT8.get() or ACTIVE.get()

def _workspace_guard(total):
    return max(1024*MiB,total//16)

def capacity(total, free, reserve, current):
    # No credit for inactive allocator pages. Leave the plan's workspace,
    # driver reserve and extra room for a new split or a different process.
    return max(0,min(total*3//8,current+free-reserve-_workspace_guard(total)))

def identity(layer):
    patch=getattr(layer,'weight_lowvram_function',None)
    return _patch_identity(patch)

def _int8_key(layer):
    from .grouped_cast import compatible_functions
    if not compatible_functions(layer) or getattr(layer,'bias_function',None):
        return None
    chain = getattr(layer,'weight_function',None)
    if not chain:
        return identity(layer)
    # Postcast LoRA lives in a wrapper, not in weight_lowvram_function.
    # Include every factor in order as well as checking actual merged bits.
    return _patch_identity(chain[0].patch)

def _patch_identity(patch):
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
        self.resume_at=0
        self.last_step=False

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
        # Wait for a sustained margin before refilling a shrinking set.
        self.resume_at=max(self.resume_at,self.used+max(HEAD_BYTES*56,512*MiB))

def guard(acquiring=False):
    state=_state()
    cache=getattr(state,'shards',None)
    from ..attention import qkv_pipeline
    tab=getattr(qkv_pipeline._session(),'rope_table',None)
    if tab is not None and tab.large:
        free,total=torch.cuda.mem_get_info(tab.device)
        if free<max(total//10,1024*MiB):
            if cache is not None and cache.used:cache.trim(0)
            if torch.cuda.mem_get_info(tab.device)[0]<max(total//10,1024*MiB):
                qkv_pipeline.release_table()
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
    cache=getattr(_state(),'shards',None)
    if cache is not None:cache.clear(True)
    from ..attention.qkv_pipeline import release_table
    release_table()

def release_for_workspace(shortfall=0,total=0):
    cache=getattr(_state(),'shards',None)
    if cache is None or not cache.used:
        from ..attention.qkv_pipeline import release_table
        return release_table()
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

def _last_interval(options,sigmas):
    # Inspect once at the start of a forward. Unknown schedules keep the
    # previous policy. No step counters inferred from the number of calls.
    actual=options.get('sigmas')
    if (not isinstance(actual,torch.Tensor) or actual.numel()!=1
            or not isinstance(sigmas,torch.Tensor) or sigmas.ndim!=1 or len(sigmas)<3):
        return False
    from ..core.sampling_schedule import sample_sigma_boundaries
    boundaries=sample_sigma_boundaries(sigmas)
    return bool(boundaries and float(actual.detach().float().item())==boundaries[-2])

def _admit_fill(cache,options,sigmas,heads,plan,total,limit):
    if options.get('v100_h3_block_index')==0:
        cache.last_step=_last_interval(options,sigmas)
    if cache.last_step:
        cache.stats['shard_last_read_only']+=1
        return False
    if cache.resume_at:
        if limit<cache.resume_at:
            cache.stats['shard_cooldown']+=1
            return False
        cache.resume_at=0
    if getattr(sigmas,'ndim',0)==1 and len(sigmas)==3:
        # At most one reuse under Euler. A transfer must survive a full
        # block sweep, not just the current pipelined allocation. The
        # ordinary workspace limit still has absolute priority.
        from .weight_profile import _BLOCK_COUNT
        target=min(total*3//8,heads*HEAD_BYTES*_BLOCK_COUNT)
        margin=getattr(plan,'secondary_margin_bytes',None)
        if margin is not None and margin+cache.used<target+_workspace_guard(total):
            cache.stats['shard_low_return']+=1
            return False
    return True

def request(layer,weight,heads,device,options,plan,executor=None,workspace=(0,0)):
    state=_state()
    int8 = _INT8.get() is not None
    if (state is None or plan is None or not options.get('v100_h3_qkv_resident',True)
            or options.get('v100_h3_weight_profile')!=(INT8_CONVROT_PROFILE if int8 else FP8_E4M3_PROFILE)
            or weight.shape!=(21504,5376) or weight.dtype!=torch.float16
            or not weight.is_contiguous() or not 0<heads<=56
            or not weight.is_cuda or torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing()
            or torch.cuda.get_device_capability(weight.device)!=(7,0)):return None
    if int8:
        from .video_int8_decode import active
        if not active() or getattr(layer,'quant_format',None)!='int8_tensorwise':
            return None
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
    allow=_admit_fill(cache,options,sigmas,heads,plan,total,limit)
    room=allow and cache.used+(heads-previous)*HEAD_BYTES<=limit
    if not room and not previous:
        if allow:stats['shard_no_room']+=1
        return None
    try:
        key=_int8_key(layer) if int8 else identity(layer)
        if key is None or torch.cuda.mem_get_info(weight.device)[0]<64*MiB:return None
        # Recheck the actual merged FP16 bits every time, including inference
        # tensors without a version counter. One signature also spans re-splits.
        words=fp8_peer.signature(weight.view(torch.float32))
        if words is None:return None
    except (AttributeError,TypeError,KeyError,IndexError,ValueError,torch.cuda.OutOfMemoryError):
        stats['shard_unsupported']+=1
        return None
    stats['shard_check_bytes']+=words.nbytes
    if old is not None and (key!=old[1] or not torch.equal(words,old[2])):
        stats['shard_invalid']+=1
        cache.drop([layer])
        previous=0
        if not allow or cache.used+heads*HEAD_BYTES>limit:return None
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
