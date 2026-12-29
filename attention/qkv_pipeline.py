"""Stream the already scaled FP16 input. Preserve the original GEMM row groups."""
import weakref
import torch
from ..multigpu import dual_staging
from ..quantization import fp8_peer
from ..quantization.fp8_pages import ACTIVE
from ..quantization.weight_profile import FP8_E4M3_PROFILE, INT8_CONVROT_PROFILE
from contextvars import ContextVar

# A separate context owns INT8 staging. Never expose an INT8 tensor to an FP8 page cache.
INT8_PIPE = ContextVar('h3_int8_pipe', default=None)

def _session():
    return INT8_PIPE.get() or ACTIVE.get()

MIB=1<<20

def buffers(x,pool,options,chunk,plan,full):
    if (x is None or _session() is None or plan is None or not options.get('v100_h3_qkv_pipe',True)
            or options.get('v100_h3_weight_profile') not in (FP8_E4M3_PROFILE, INT8_CONVROT_PROFILE)
            or x.dtype!=torch.float16 or x.ndim!=2 or x.size(1)!=5376 or chunk<=0
            or torch.is_grad_enabled() or torch.cuda.is_current_stream_capturing()):return
    pair=dual_staging.slots(pool,x,options)
    if not pair:return
    rows=min(2048,len(pair[0]))//chunk*chunk
    if rows<chunk or len(x)<3*rows:return
    if full and plan.secondary_margin_bytes<2*rows*x.stride(0)*2+256*MIB:return
    return tuple(t[:rows] for t in pair)

class Table:
    # Only the secondary owner touches the saved tensor.
    def __init__(self,executor,device):
        self.executor,self.device=executor,device
        self.source=self.words=self.value=None
        self.compact=False
        self.large=False

    def store(self,value):
        if self.compact:
            from .rope_compact import compress
            self.value=compress(value)
        else:
            self.value=value

    def attach(self,actor,save):
        actor._device()
        if save:self.store(actor.items['rope'])
        else:actor.items['rope']=self.value

    def discard(self):
        self.value=None

    def close(self):
        if self.executor is None:self.discard()
        else:self.executor.submit(self.discard).result()
        self.source=self.words=None

def release_table():
    s=_session()
    tab=getattr(s,'rope_table',None)
    if tab is None:return False
    s.rope_blocked=tab.source
    tab.close()
    s.rope_table=None
    s.stats['rope_release']+=1
    return True

def rope(source,device,options,executor=None):
    """A different forward, layout, device or content must stage a fresh table."""
    s=_session()
    if (s is None or source is None or not options.get('v100_h3_rope_reuse',True)
            or options.get('v100_h3_weight_profile') not in (FP8_E4M3_PROFILE, INT8_CONVROT_PROFILE)
            or source.dtype!=torch.float32 or not source.is_contiguous()
            or source.numel()>100000000 or torch.cuda.is_current_stream_capturing()):return None,False
    tab=s.rope_table
    large=source.nbytes>128*MIB
    if large and (source.ndim!=6 or tuple(source.shape[2:])!=(1,48,2,2)
                  or source.shape[0]!=1):return None,False
    blocked=getattr(s,'rope_blocked',None)
    if tab is None and blocked is not None and blocked() is source:return None,False
    try:words=fp8_peer.signature(source)
    except torch.cuda.OutOfMemoryError:words=None
    if words is None:
        release_table()
        return None,False
    key=(source.device,source.data_ptr(),source.shape,source.stride())
    if tab is not None:
        if (tab.executor is executor and tab.device==device and tab.source() is source
                and tab.key==key and torch.equal(tab.words,words)):
            s.stats['rope_reuse']+=1
            s.stats['rope_saved']+=source.nbytes
            return tab,True
        tab.close()
        s.rope_table=None
    free,total=torch.cuda.mem_get_info(device)
    if free<source.nbytes+512*MIB:return None,False
    tab=Table(executor,device)
    if large:
        tab.large=True
        # Full table is already charged by the attention plan. Retain it
        # only with room for the next layer; otherwise use a half-size copy.
        reserve=max(total//10,1024*MIB)
        if free<reserve+source.nbytes or source.nbytes>total//32:return None,False
        tab.compact=free-source.nbytes<total//3
        if tab.compact and free<reserve+source.nbytes*3//2:return None,False
    tab.source,tab.words,tab.key=weakref.ref(source),words,key
    return tab,False

def remember(tab):
    s=_session()
    if tab.value is None:
        s.rope_blocked=tab.source
        s.stats['rope_pack_fallback']+=1
        return
    s.rope_table=tab
    s.stats['rope_load']+=1
    if tab.compact:s.stats['rope_compact']+=1

def project(attention,x,weight,qw,kw,rope,start,heads,chunk,outputs,first):
    from ..multigpu.dual_attention import _local_qkv_chunk
    for off in range(0,len(x),chunk):
        part=x[off:off+chunk]
        lo=start+off
        hi=lo+len(part)
        res=_local_qkv_chunk(attention,part,weight,qw,kw,None if rope is None else rope[:,lo:hi],
            heads,already_scaled=True,destinations=outputs,start=lo,first_head=first)
        if res is not None:
            for target,src in zip(outputs,res):
                target[:,:,lo:hi].copy_(src[:,first:first+target.size(1)])
            del res,src

class Peer:
    """Two device slots, with a completion fence for each slot's last GEMM."""
    def __init__(self,actor,full):
        self.actor=actor
        self.full=full

    def open(self,rows,hidden):
        a=self.actor
        a._device()
        if a.qkv is None:return False
        try:
            x=a.items.get('x')
            if x is None:x=torch.empty((2*rows,hidden),device=a.device,dtype=torch.float16)
            if x.size(0)<2*rows or x.size(1)!=hidden or x.dtype!=torch.float16:return False
            self.rows=rows
            self.copy=torch.cuda.Stream(device=a.device)
            self.copy.wait_stream(torch.cuda.current_stream())
            self.done=[None,None]
            a.items['x']=x
            return True
        except torch.cuda.OutOfMemoryError:
            return False

    def receive(self,i,lo,host):
        a=self.actor
        a._device()
        buf=a.items
        t=buf['x'][i*self.rows:i*self.rows+len(host)]
        with torch.cuda.stream(self.copy):
            if self.done[i] is not None:self.copy.wait_event(self.done[i])
            t.copy_(host,non_blocking=True)
            ready=self.copy.record_event()
        compute=torch.cuda.current_stream()
        compute.wait_event(ready)
        h=int(a.attention.heads) if self.full else a.heads
        project(a.attention,t,buf['qkv_weight'],buf['q_norm'],buf['k_norm'],buf.get('rope'),
                lo,h,a.key_chunk,a.qkv,h-a.heads)
        self.done[i]=compute.record_event()
        # The producer only needs DMA completion to overwrite the host slot.
        ready.synchronize()

    def drain(self):
        self.actor._device()
        self.copy.synchronize()
        torch.cuda.current_stream().synchronize()
        self.actor.release_qkv_inputs()

def run(executor,actor,pair,x,qweight,qw,kw,rope,heads,outputs,full,peer=None):
    from .graph_attention import _secondary_worker
    if pair is None or outputs is None:return False
    def submit(fn,*args):
        return executor.submit(_secondary_worker,fn,*args)
    rows=len(pair[0])
    if peer is None:
        peer=Peer(actor,full)
        if not submit(peer.open,rows,x.size(1)).result():return False
    send=torch.cuda.Stream(device=x.device)
    main=torch.cuda.current_stream(x.device)
    pending=[None,None]
    available=[None,None]
    def queue(lo,i):
        if pending[i] is not None:
            pending[i].result()
            pending[i]=None
        part=x[lo:lo+rows]
        with torch.cuda.stream(send):
            pair[i][:len(part)].copy_(part,non_blocking=True)
            available[i]=send.record_event()
    try:
        send.wait_stream(main)
        queue(0,0)
        queue(rows,1)
        for j,lo in enumerate(range(0,len(x),rows)):
            i=j%2
            part=x[lo:lo+rows]
            project(actor.attention,part,qweight,qw,kw,rope,lo,
                    int(actor.attention.heads) if full else heads,actor.key_chunk,outputs,0)
            available[i].synchronize()
            pending[i]=submit(peer.receive,i,lo,pair[i][:len(part)])
            if lo>=rows and lo+rows<len(x):queue(lo+rows,1-i)
        for task in pending:
            if task is not None:task.result()
        main.synchronize()
    finally:
        try:send.synchronize()
        finally:submit(peer.drain).result()
    stats=_session().stats
    stats['pipe_full' if full else 'pipe_split']+=1
    stats['pipe_tiles']+=(len(x)+rows-1)//rows
    return True

def direct(state,attention,x,weights,norms,rotations,heads,chunk,pool,options,plan,outputs=None):
    """Same transfer path for the ordinary allocator. Full-width SOL keeps its own outputs."""
    from .graph_attention import _SecondaryActor
    full=outputs is not None
    pair=buffers(x,pool,options,chunk,plan,full)
    if pair is None:return None
    other=int(attention.heads)-heads
    device=weights[1].device
    actor=_SecondaryActor(device,attention,pool,other,chunk,None)
    if not full:
        outputs=tuple(tuple(torch.empty((1,h,len(x),int(attention.head_dim)),device=w.device,dtype=torch.float16)
                      for _ in range(3)) for h,w in zip((heads,other),weights))
    actor.qkv=outputs[1]
    actor.items.update(qkv_weight=weights[1],q_norm=norms[1][0],k_norm=norms[1][1],rope=rotations[1])
    # The ordinary allocator's secondary outputs may have been allocated on
    # a different stream from the fixed worker. Finish that ownership handoff.
    torch.cuda.current_stream(device).synchronize()
    if run(state._graph_executor,actor,pair,x,weights[0],*norms[0],rotations[0],heads,outputs[0],full):
        return outputs
    return None
