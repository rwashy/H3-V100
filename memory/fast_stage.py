"""One block of streamed FP8 projections. No cross-step host buffer ownership."""
from copy import copy
import torch
from ..quantization import fp8_fusion
from ..quantization.fp8_pages import _identity
from ..quantization.fp8_shards import identity
from ..quantization.fp8_readout_reuse import _fast_cast_supported,remember
MiB=1<<20

def source(layer,dtype,device,opts):
    from comfy.ops import vbar_above_watermark
    from ..quantization.lora_precision import _policy
    try:
        if (hasattr(layer,'_prefetch') or layer._pin_state['writable'] or
                not vbar_above_watermark(layer) or layer._v[0].device!=device.index or
                _policy(layer,dtype,device,opts)!='pinned' or not _fast_cast_supported(layer)
                or getattr(layer,'bias_lowvram_function',None) is not None):
            return None
        w=layer.weight
        patch=layer.weight_lowvram_function
        shapes=((5376,7168),) if dtype==torch.float32 else ((5376,14336),(21504,5376))
        if (tuple(w.shape) not in shapes
                or not w._qdata.is_contiguous() or w._params.scale.dtype!=torch.float32):return None
        value=fp8_fusion.eligible(patch)
        if value is None or (dtype==torch.float32 and value[1].size(0)>128):return None
        key=identity(layer)
        if key is None:return None
        pins=[]
        for owner,sub in ((layer,'weights-fast'),(patch,'patches-fast')):
            p=owner._pins[sub]
            if not p.get('registered') or p.get('dirty') or p.get('pin') is None:return None
            pins.append(p['pin'])
        if pins[0].nbytes!=layer._v[2] or pins[1].nbytes>32*MiB:return None
        return (id(layer._v),id(w),_identity(w._qdata),_identity(w._params.scale),key,
                id(patch.patches[patch.key][0]),*map(_identity,pins)),tuple(pins)
    except (IndexError,TypeError,KeyError,ValueError,AttributeError):
        return None

def split(slab,sizes,offset=0):
    first,second=sizes
    return slab.narrow(0,offset,first),slab.narrow(0,offset+first,second)

class Stage:
    def __init__(self,block,x,opts,state):
        self.options=opts
        self.stats=state.stats
        self.device=x.device
        self.main=torch.cuda.current_stream(x.device)
        self.qkv=block.attn.qkv_proj
        self.ready=None
        self.host=[]
        self.offer=None
        self.items={}
        self.stream=None
        self.started=False
        self.fc2=block.mlp.fc2
        self.out=block.attn.out_proj
        self.slab=None
        self.bank=None
        self.next=None
        self.target=None
        self.used=set()

    def plan(self,block,x,state,mp):
        from ..quantization.fp8_overlap import floor,Store
        free,total=torch.cuda.mem_get_info(self.device)
        self.spare=max(704*MiB,3*x.nbytes)
        idx=self.options.get('block_index')
        incoming=None
        if x.ndim==2 and type(idx)==int:
            bank=state.overlap
            if bank is None or bank.device!=self.device:
                if bank is not None:bank.close()
                bank=state.overlap=Store(state,self.device)
            self.bank=bank
            if bank.shape!=tuple(x.shape):
                bank.release()
                bank.links.clear()
                bank.last=None
                bank.shape=tuple(x.shape)
            if bank.last is not None and bank.last[0]+1==idx:
                bank.links[bank.last[1]]=self.qkv
            bank.last=idx,self.qkv
            incoming=bank.incoming
            bank.incoming=None
            if incoming is not None and incoming[0] is self.qkv and incoming[3] is None:
                k,slab=incoming[1:3]
                if slab.device==self.device and k[0]==self.main:
                    self.slab=slab
                    self.items[self.qkv]=(k[1],torch.float16,split(slab,k[2]))
            elif incoming is not None:self.stats['stage_skip']+=1
            self.target=bank.links.get(self.qkv)
        if x.nbytes>=256*MiB:self.spare=max(self.spare,floor(block,x,self.options,total))
        budget=min(160*MiB,free-self.spare+(self.slab.nbytes if self.slab is not None else 0))
        if budget<36*MiB and not self.items:
            self.stats['stage_low']+=1
            return False
        for layer,dt in ((block.attn.out_proj,torch.float32),(block.mlp.fc2,torch.float16)):
            info=source(layer,dt,self.device,self.options)
            if info is None:
                self.stats['stage_no_pin']+=1
                continue
            key,pins=info
            need=sum(p.nbytes for p in pins)
            if need>budget:
                self.stats['stage_low']+=1
                continue
            self.items[layer]=(key,dt,None)
            budget-=need
        # A lone transfer costs a fence without unlocking the QKV relay.
        # Still consume a valid incoming QKV copy when this pair misses.
        if self.fc2 not in self.items or self.out not in self.items:
            self.stats['stage_pair_skip']+=1
            self.items.pop(self.fc2,None)
            self.items.pop(self.out,None)
        if not self.items:return False
        if self.target is not None and self.fc2 in self.items and self.out in self.items:
            nxt=source(self.target,torch.float16,self.device,self.options)
            if nxt is not None:
                sizes=tuple(p.nbytes for p in nxt[1])
                if sum(sizes)<=min(160*MiB,free-self.spare+(0 if self.slab is None else self.slab.nbytes)):
                    self.next=(nxt[0],sizes)
        with mp.pause_malloc_graph():
            if getattr(state,'stream',None) is None:state.stream=torch.cuda.Stream(device=self.device)
            self.stream=state.stream
            if self.stream.device!=self.device:return False
        return True

    def fence(self):
        if self.ready is not None:
            if not self.ready.query():
                self.stats['stage_wait']+=1
                self.ready.synchronize()
            self.ready=None
            self.host.clear()

    def launch(self,linear,stack):
        if (self.main!=torch.cuda.current_stream(self.device) or torch.cuda.is_current_stream_capturing()
                or not callable(getattr(stack,'callback',None))):return
        if self.started:
            if (linear is self.fc2 and self.next is not None and self.slab is not None
                    and not self.items and len(self.used)==2):
                self.send(stack)
            return
        if self.qkv is not linear or not self.items:return
        self.started=True
        from comfy.model_prefetch import pause_malloc_graph
        try:
            jobs=[]
            size=0
            for layer,(key,dt,_) in list(self.items.items()):
                info=source(layer,dt,self.device,self.options)
                if layer is self.qkv or info is None or info[0]!=key:
                    del self.items[layer]
                    self.stats['stage_changed']+=1
                    continue
                sizes=tuple(p.nbytes for p in info[1])
                jobs.append((layer,key,dt,info[1],sizes,size))
                size+=sum(sizes)
            # Recheck both at the transfer point, after earlier casts and
            # head scheduling may have consumed a projection or changed pins.
            if len(jobs)!=2:
                self.stats['stage_pair_late']+=1
                self.items.clear()
                return
            if self.next is not None:size=max(size,sum(self.next[1]))
            if self.slab is None or self.slab.nbytes<size:
                self.slab=None
                if torch.cuda.mem_get_info(self.device)[0]<max(640*MiB,self.spare-64*MiB)+size:
                    self.stats['stage_busy']+=1
                    self.items.clear()
                    return
                with pause_malloc_graph():
                    self.slab=torch.empty(size,dtype=torch.uint8,device=self.device)
            self.stream.wait_stream(self.main)
            with torch.cuda.stream(self.stream):
                for layer,key,dt,pins,sizes,off in jobs:
                    dst=split(self.slab,sizes,off)
                    self.host.append(pins)
                    for a,b in zip(dst,pins):a.copy_(b,non_blocking=True)
                    self.items[layer]=(key,dt,dst)
                    self.stats['stage_sent']+=1
                    self.stats['stage_bytes']+=sum(sizes)
                self.ready=self.stream.record_event()
                stack.callback(self.fence)
        except BaseException as exc:
            self.stream.synchronize()
            self.items.clear()
            self.host.clear()
            self.ready=None
            if not isinstance(exc,torch.cuda.OutOfMemoryError):raise
            self.stats['stage_oom']+=1

    def send(self,stack):
        key,sizes=self.next
        self.next=None
        if (sum(sizes)>self.slab.nbytes or self.bank is None or self.bank.incoming is not None
                or torch.cuda.mem_get_info(self.device)[0]<640*MiB):return
        src=source(self.target,torch.float16,self.device,self.options)
        if src is None or src[0]!=key:return
        try:
            self.stream.wait_stream(self.main)
            with torch.cuda.stream(self.stream):
                self.host.append(src[1])
                for d,h in zip(split(self.slab,sizes),src[1]):d.copy_(h,non_blocking=True)
                self.ready=self.stream.record_event()
                stack.callback(self.fence)
            self.offer=(self.target,(self.main,key,sizes),self.slab,None)
            self.stats['stage_qkv_sent']+=1
        except BaseException as exc:
            self.stream.synchronize()
            self.host.clear()
            self.ready=None
            if not isinstance(exc,torch.cuda.OutOfMemoryError):raise
            self.stats['stage_oom']+=1

    def take(self,layer,device,dtype,share):
        item=self.items.pop(layer,None)
        if item is None:return None
        key,dt,dst=item
        if dst is None:
            if not self.started:
                self.items.pop(self.fc2,None)
                self.items.pop(self.out,None)
            self.stats['stage_early']+=1
            return None
        if (self.device!=device or dt!=dtype or self.main!=torch.cuda.current_stream(device)
                or torch.cuda.is_current_stream_capturing() or (dt==torch.float32 and not share)):
            self.stats['stage_path']+=1
            return None
        cur=source(layer,dt,device,self.options)
        if cur is None or cur[0]!=key:
            self.stats['stage_invalid']+=1
            return None
        from comfy.memory_management import interpret_gathered_like
        from ..quantization.lora_precision import _UnsupportedSource
        self.fence()
        try:
            patch=layer.weight_lowvram_function
            entry,=patch.patches[patch.key]
            up,down,gain=fp8_fusion.eligible(patch)
            if torch.cuda.mem_get_info(device)[0]<2*layer.weight.numel()+2*(up.numel()+down.numel())+384*MiB:
                self.stats['stage_pressure']+=1
                return None
            src,bias=interpret_gathered_like([layer.weight,None],dst[0])
            prepared,=patch.prepare(dst[1],None,copy=False,commit=False)
            left,right=prepared[1].weights[:2]
            if (bias is not None or src._layout_cls!=layer.weight._layout_cls or
                    src._qdata.device!=device or src._qdata.dtype!=layer.weight._qdata.dtype or
                    tuple(src._qdata.shape)!=tuple(layer.weight.shape) or src._params.scale.device!=device
                    or any(x.device!=device or x.shape!=ref.shape or x.dtype!=ref.dtype
                           for x,ref in ((left,up),(right,down)))):return None
            if dt==torch.float32:
                local=copy(patch)
                local.prepared_patches=[prepared]
                result=remember(local(src.to(dtype=dt).dequantize()),src._qdata,entry,left,right)
            else:
                result=fp8_fusion.merge(src,device,left,right,gain)
            if result is not None:
                if layer is self.qkv:self.stats['stage_qkv']+=1
                else:
                    self.used.add(layer)
                    self.stats['stage_out' if dt==torch.float32 else 'stage_fc2']+=1
            return result
        except (torch.cuda.OutOfMemoryError,_UnsupportedSource):
            self.stats['stage_fallback']+=1
            return None

    def close(self):
        self.fence()
        if self.offer is not None:self.bank.incoming=self.offer
        self.stats['stage_unused']+=len(self.items)
        self.items.clear()
