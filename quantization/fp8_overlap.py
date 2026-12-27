"""Sampler-local primary FP8 QKV. Never persist expanded or patched weights."""
from dataclasses import dataclass
import torch
from .fp8_pages import ACTIVE, _identity
MiB=1<<20
ENABLED=True

def floor(block,x,opts,total):
    from ..core.tokenwise_chunking import _mlp_weight_pair_driver_target_bytes
    from .fp8_residual import WindowBudget,window_rows
    # Keep norm, prepared MLP pair, and a usable residual window. Phases
    # are sequential. The stage buffers are counted separately, once.
    reserve=max(512*MiB,int(.04*total))
    pair=_mlp_weight_pair_driver_target_bytes(block.mlp,opts)
    tile=min(640,x.size(0))
    rows=min(window_rows(tile,x.size(1)*4),x.size(0))
    windows=WindowBudget(0,x.size(1),block.mlp.fc1.out_features,keep_swiglu=True,indexed=True)
    return max(3*x.nbytes, reserve+2*x.nbytes+2*MiB+x.size(0)*8,
               reserve+pair+windows.peak(rows,tile))

def pristine(layer,d,opts):
    from comfy.ops import vbar_above_watermark
    from comfy.memory_management import vram_aligned_size
    from .lora_precision import _policy
    from .fp8_shards import identity
    try:
        if (hasattr(layer,'_prefetch') or not vbar_above_watermark(layer)
                or layer._pin_state['writable'] or layer._pin_state['fast_disk']
                or layer._v[0].device!=d.index
                or layer.weight_lowvram_function.prepared_patches is not None
                or _policy(layer,torch.float16,d,opts)!='pinned'):return None
        pin=layer._pins.get('weights',{})
        buf=pin.get('pin')
        if (not pin.get('registered') or pin.get('dirty') or not isinstance(buf,torch.Tensor)
                or buf.device.type!='cpu' or buf.dtype!=torch.uint8 or buf.ndim!=1
                or not buf.is_contiguous() or buf.nbytes!=layer._v[2]
                or buf.nbytes!=vram_aligned_size([layer.weight,None])):return None
        w=layer.weight
        lora=identity(layer)
        if lora is None:return None
        key=(d,id(layer._v),id(w),_identity(w._qdata),_identity(w._params.scale),_identity(buf),lora)
        return key,buf
    except (KeyError,AttributeError,TypeError,ValueError,IndexError):
        return None

class Store:
    def __init__(self,state,device):
        self.stats=state.stats
        self.device=device
        self.links={}
        self.last=None
        self.incoming=None
        self.cache={}
        self.used=0
        self.highwater=0
        self.reenter=0
        self.shape=None
    def discard(self,m):
        old=self.cache.pop(m,None)
        if old is not None:self.used-=old[1].nbytes
    def release(self):
        if self.cache:
            self.stats['qkv_trim']+=len(self.cache)
            # A late workspace request should not cause a new cache fill
            # at the same pressure on the very next layer.
            self.reenter=max(self.reenter,self.highwater+max(self.used,128*MiB))
        self.cache.clear()
        self.used=0
        self.incoming=None
    def close(self):
        self.release()
        self.links.clear()
        self.last=None

def release(device):
    bank=getattr(ACTIVE.get(),'overlap',None)
    if bank is not None and bank.device==device and (bank.cache or bank.incoming):
        bank.release()
        return True
    return False

@dataclass
class Ticket:
    bank: Store
    layer: object
    fc2: object
    target: object
    options: dict
    device: object
    main: object
    slab: object
    source: object
    admission: int
    spare: int
    max_bytes: int
    source_key: object=None
    sent: object=None
    consumed: bool=False

def plan(state,block,x,opts,free,total,stage):
    if not ENABLED or x.ndim!=2 or not x.size(0) or x.dtype!=torch.float32:return None
    d=x.device
    idx=opts.get('block_index')
    if type(idx)!=int:return None
    layer=block.attn.qkv_proj
    bank=state.overlap
    if bank is None or bank.device!=d:
        if bank is not None:bank.close()
        state.overlap=bank=Store(state,d)
    if bank.shape!=tuple(x.shape):
        bank.release()
        bank.shape=tuple(x.shape)
        bank.reenter=bank.highwater=0
    if bank.last is not None and bank.last[0]+1==idx:
        bank.links[bank.last[1]]=layer
    bank.last=idx,layer
    target=bank.links.get(layer)
    incoming=bank.incoming
    bank.incoming=None
    if incoming is not None and incoming[0] is not layer:
        state.stats['qkv_skip']+=1
        incoming=None
    admission=floor(block,x,opts,total)
    # An existing stage replaces the two lookahead allocations exactly.
    reuse=incoming is not None and incoming[2].nbytes==stage
    net=free-(0 if reuse else stage)
    bank.highwater=net
    if bank.cache and net<admission:
        bank.release()
    if net<max(704*MiB,3*x.nbytes):
        state.stats['qkv_low']+=1
        return None
    source=None
    if layer in bank.cache or incoming is not None:
        current=pristine(layer,d,opts)
        previous=bank.cache.get(layer)
        if previous is not None:
            if current is not None and previous[0]==current[0] and current[1] is previous[2]:
                source=previous[1]
            else:
                bank.discard(layer)
                state.stats['qkv_invalid']+=1
        if source is None and reuse:
            if current is not None and incoming[1]==current[0] and current[1] is incoming[3]:
                source=incoming[2]
            else:state.stats['qkv_invalid']+=1
    if target in bank.cache:target=None
    if source is None and target is None:return None
    return Ticket(bank,layer,block.mlp.fc2,target,opts,d,torch.cuda.current_stream(d),
                  incoming[2] if reuse else None,source,admission,net,total//16,
                  current[0] if source is not None else None)

def allocate(t,selected):
    if t.slab is None:
        t.slab=torch.empty(sum(buf.nbytes for _,_,buf,_ in selected),device=t.device,dtype=torch.uint8)
    ptr=0
    pending={}
    for m,dt,buf,key in selected:
        pending[m]=(key,dt,buf,t.slab.narrow(0,ptr,buf.nbytes))
        ptr+=buf.nbytes
    return pending

def consume(t,m,d,dt):
    if (t is None or t.layer is not m or t.source is None or t.consumed or dt!=torch.float16
            or d!=t.device or torch.cuda.current_stream(d)!=t.main):return None
    from comfy.memory_management import interpret_gathered_like
    from .lora_precision import _from_source,_UnsupportedSource
    t.consumed=True
    cur=pristine(m,d,t.options)
    if cur is None or cur[0]!=t.source_key:
        t.bank.discard(m)
        t.bank.stats['qkv_invalid']+=1
        return None
    try:
        src=interpret_gathered_like([m.weight,None],t.source[:cur[1].nbytes])[0]
        value=_from_source(m,d,dt,source=src)
    except (_UnsupportedSource,torch.cuda.OutOfMemoryError):
        t.bank.release()
        t.bank.stats['qkv_fallback']+=1
        return None
    t.bank.stats['qkv_relay' if t.source is t.slab else 'qkv_resident']+=1
    return value

def send(t,linear,state):
    if (t is None or t.fc2 is not linear or t.target is None or t.sent is not None
            or torch.cuda.current_stream(t.device)!=t.main):return
    from comfy.model_prefetch import pause_malloc_graph
    src=pristine(t.target,t.device,t.options)
    if src is None:return
    key,host=src
    if host.nbytes>t.slab.nbytes:return
    free,total=torch.cuda.mem_get_info(t.device)
    if free<max(512*MiB,int(total*.04)):return
    # An admitted extra slot holds only the original FP8 and scale. Never
    # release Comfy-owned pages to create a cache entry.
    keep=(min(t.spare,free)>=max(t.bank.reenter,t.admission+host.nbytes+128*MiB)
          and t.bank.used+host.nbytes<=t.max_bytes)
    dst=None
    if keep:
        try:
            with pause_malloc_graph():dst=torch.empty_like(host,device=t.device)
        except torch.cuda.OutOfMemoryError:
            t.bank.stats['qkv_pressure']+=1
    if dst is None:dst=t.slab[:host.nbytes]
    try:
        stream=state.stream
        stream.wait_stream(t.main)
        with torch.cuda.stream(stream):
            dst.copy_(host,non_blocking=True)
            ready=stream.record_event()
        t.sent=(ready,key,host,dst)
    except BaseException:
        state.stream.synchronize()
        raise

def finish(t):
    if t is None or t.sent is None:return
    ev,key,host,dst=t.sent
    # Do not let Comfy unpin or reuse source storage while the DMA is live.
    if not ev.query():
        t.bank.stats['qkv_wait']+=1
        ev.synchronize()
    t.bank.stats['qkv_sent']+=1
    if dst.data_ptr()==t.slab.data_ptr():
        t.bank.incoming=(t.target,key,t.slab,host)
    else:
        t.bank.discard(t.target)
        t.bank.cache[t.target]=(key,dst,host)
        t.bank.used+=dst.nbytes
        t.bank.stats['qkv_insert']+=1
        t.bank.stats['qkv_peak_bytes']=max(t.bank.stats['qkv_peak_bytes'],t.bank.used)
