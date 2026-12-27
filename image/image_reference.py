"""Experimental, sampler-local reference features for single-branch W4A8 edits."""
from collections import Counter
from contextvars import ContextVar
import math
import torch
from ..quantization.grouped_mlp import MIN_WINDOW_ROWS
from ..quantization.fp8_residual import ResidualWindows,valid_segments
from . import image_ref_budget
from ..quantization.weight_profile import WEIGHT_PROFILE_OPTION_KEY,W4A8_IMAGE_PROFILE

SESSION=ContextVar('h3_w4_session',default=None)
ENABLED=ContextVar('h3_w4_ref_enabled',default=True)
OBSERVER=ContextVar('h3_w4_ref_observer',default=None)
SLICE='_h3_w4_ref_slice'

def sample(executor,*args,**kwargs):
    # The state and CPU pages belong to this invocation only. Never retain
    # allocations from a Comfy block/graph or reuse across a model switch.
    guider=args[0] if args else kwargs.get('model_wrap')
    sigmas=args[1] if len(args)>1 else kwargs.get('sigmas')
    state=None
    if (ENABLED.get() and torch.is_tensor(sigmas) and sigmas.ndim==1
            and 4<=len(sigmas)<=101 and getattr(guider,'cfg',1.)==1.):
        seq=sigmas.detach().cpu().tolist()
        if all(math.isfinite(a) and a>b>=0 for a,b in zip(seq,seq[1:])):
            state=State(seq[:-1])
    token=SESSION.set(state)
    try:
        return executor(*args,**kwargs)
    finally:
        SESSION.reset(token)
        if state and hasattr(state,'direct'):
            state.direct.close()
        observe=OBSERVER.get()
        if observe is not None:
            observe(state.summary() if state else dict(mode='off' if not ENABLED.get() else 'unsupported'))
        if state:state.release()

def live(t,a,b):return torch.cat((t[:a],t[b:]),0)

def shape(x,opts,mods):
    seg=getattr(opts.get('minimax_h3_layout'),'segments',())
    if (len(seg)<3 or seg[0][2]!='text' or seg[-1][2]!='video'
            or any(k!='ref_img' for _,_,k in seg[1:-1]) or seg[0][0]!=0 or seg[-1][1]!=len(x)
            or any(first[1]!=second[0] for first,second in zip(seg,seg[1:]))
            or any(b<=a for a,b,k in seg)
            or len(x)<MIN_WINDOW_ROWS or len(x)>=38000 or x.shape[1]!=5376 or not x.is_contiguous()
            or not valid_segments(mods,len(x)) or any(not isinstance(r,int) for a,b,r in mods)):
        return
    a,b=seg[0][1],seg[-1][0]
    if b-a<1024 or len(x)-(b-a)<=4096 or any(l<a<h or l<b<h for l,h,_ in mods):return
    branch=tuple(opts.get('cond_or_uncond',()))
    ids=tuple(opts.get('uuids',()))
    if (branch!=(0,) or len(ids)!=1 or not ids[0] or opts.get('patches_replace',{}).get('dit')
            or not opts.get('v100_flash_attention_enabled') or opts.get('v100_sol_attention_h3_enabled')
            or opts.get('v100_h3_qkv_chunking') or not opts.get('v100_h3_image_no_audio')
            or opts.get(WEIGHT_PROFILE_OPTION_KEY)!=W4A8_IMAGE_PROFILE):
        return
    return tuple(map(tuple,seg)),branch,ids,x.device,tuple(x.shape)

class State:
    def __init__(self,seq):
        self.seq=seq
        self.step=0
        self.mode='full'
        self.key=None
        self.reason=None
        self.pair={}
        self.count=Counter()
        self.history=[]
        self.stored=0
        self.admission=None
        self.ready=False
        self.release()
    def summary(self):
        return dict(mode='int8',reason=self.reason,steps=self.history,counts=dict(self.count),
                    bytes_per_slot=self.stored,blocks=getattr(self,'n',0),paired=len(self.pair),
                    admission=self.admission)
    def release(self):
        self.data=self.scales=self.pin=self.pin_sc=None
        self.entry=None
    def stop(self,why):
        self.reason=why
        self.mode='full'
        self.ready=False
        self.release()
    def alloc(self,x):
        import comfy_kitchen as ck
        if not callable(getattr(ck,'quantize_int8_rowwise',None)) or not hasattr(torch.ops.comfy_kitchen,'dequantize_int8_simple_dtype'):
            return self.stop('codec')
        rows=self.b-self.a
        self.stored=rows*(x.size(1)+4)
        required=(self.n+1)*self.stored
        host=self.host_room()
        if host is None:return
        budget=host.budget()
        self.admission=dict(required=required,budget=budget,**host._asdict())
        if required>budget:
            return self.stop('host-budget')
        self.ck=ck
        self.code=ck.DTYPE_TO_CODE[torch.float32]
        self.data=image_ref_budget.host_tensor((self.n,rows,x.size(1)),dtype=torch.int8)
        self.scales=image_ref_budget.host_tensor((self.n,rows,1),dtype=torch.float32)
        self.pin=torch.empty_like(self.data[0],pin_memory=True)
        self.pin_sc=torch.empty_like(self.scales[0],pin_memory=True)
    def host_room(self):
        try:
            return image_ref_budget.snapshot()
        except (AttributeError, ImportError, OSError, RuntimeError, ValueError, TypeError, OverflowError):
            self.stop('host-unavailable')
            return None
    def begin(self,x,opts,mods,n):
        self.mode='full'
        if self.reason:return
        key=shape(x,opts,mods)
        if key is None:return self.stop('layout-or-branch')
        sigma=opts.get('sigmas')
        if (self.step>=len(self.seq) or not torch.is_tensor(sigma) or sigma.numel()!=1
                or not math.isclose(float(sigma.item()),self.seq[self.step],rel_tol=1e-5,abs_tol=1e-6)):
            return self.stop('schedule')
        if self.key is None:
            self.key=key
            self.a,self.b=key[0][0][1],key[0][-1][0]
            self.n=n
        if key!=self.key or n!=self.n:return self.stop('condition-change')
        self.step+=1
        self.next=0
        if self.data is not None:
            host=self.host_room()
            if host is None:return
            if host.pressured():return self.stop('host-pressure')
        # One clean step, capture on the second, refresh around the midpoint.
        if self.step>1:
            if not self.ready or self.step==len(self.seq)//2+1 and len(self.seq)>=6:
                if self.data is None:
                    try:self.alloc(x)
                    except (RuntimeError,MemoryError,KeyError,AttributeError,OSError,ValueError,OverflowError) as e:
                        return self.stop('allocate-'+type(e).__name__)
                    if self.reason:return
                self.pair.clear()
                self.ready=False
                self.mode='write'
            else:self.mode='read'
        self.history.append(self.mode)
    def write(self,h,i):
        rows,sc=self.ck.quantize_int8_rowwise(h[self.a:self.b])
        if rows.shape!=self.pin.shape or sc.shape!=self.pin_sc.shape or rows.dtype!=torch.int8 or sc.dtype!=torch.float32:
            return self.stop('codec-shape')
        stream=torch.cuda.current_stream(h.device)
        self.pin.copy_(rows,non_blocking=True)
        self.pin_sc.copy_(sc,non_blocking=True)
        stream.synchronize()
        self.data[i].copy_(self.pin)
        self.scales[i].copy_(self.pin_sc)
        self.count['write']+=1
    def read(self,dev,i):
        self.pin.copy_(self.data[i])
        self.pin_sc.copy_(self.scales[i])
        # A slot can be overwritten only after this stream consumed it.
        q=self.pin.to(dev,non_blocking=True)
        s=self.pin_sc.to(dev,non_blocking=True)
        self.event.record(torch.cuda.current_stream(dev))
        self.count['read']+=1
        return torch.ops.comfy_kitchen.dequantize_int8_simple_dtype(q,s,self.code)
    def execute(self,block,i,n,x,t,mods,rope,opts):
        if i==0:self.begin(x,opts,mods,n)
        if self.mode=='full':return None
        if i!=self.next:raise RuntimeError('reference replay block order changed')
        self.next+=1
        from comfy.ldm.minimax.model import _mod_gate,_mod_scale_shift
        a,b=self.a,self.b
        replay=self.mode=='read'
        if replay:
            if i==0:
                # The allocation graph owns the packed input outside of
                # the repeated block scope. Work on a contiguous suffix of
                # that same tensor so no block allocation has to escape.
                self.entry=x
                gap=b-a
                x[gap:b].copy_(x[:a] if gap>=a else x[:a].clone())
                x=x[gap:]
                self.event=torch.cuda.Event()
            else:self.event.synchronize()
            mods=[(l,h,k) if h<=a else (l-b+a,h-b+a,k) for l,h,k in mods if h<=a or l>=b]
        sa,ca,ga,sm,cm,gm=block.adaln_proj(t)
        h=_mod_scale_shift(block.norm1(x),sa,ca,mods)
        if replay:
            h=torch.cat((h[:a],self.read(h.device,i),h[a:]),0)
            opts=dict(opts)
            opts[SLICE]=(a,b)
        else:
            try:self.write(h,i)
            except (RuntimeError,MemoryError,NotImplementedError) as e:
                if isinstance(e,RuntimeError) and not isinstance(e,(torch.cuda.OutOfMemoryError,NotImplementedError)):raise
                self.stop('write-'+type(e).__name__)
        x=_mod_gate(x,ga,block.attn(h,rope_freqs=rope,transformer_options=opts),mods)
        del h
        plan=ResidualWindows(block,sm,cm,gm,mods)
        if replay:
            plan.ref_pair=self.pair.get(i)
        x=block.mlp(x,residual_windows=plan)
        paired=getattr(plan,'used_pair',None)
        self.count[('read' if replay else 'write')+('_pair' if paired else '_fallback')]+=1
        if not replay and paired:self.pair[i]=paired
        if i+1==n:
            if replay:
                self.event.synchronize()
                # Only generated image rows feed the final layer. Restore
                # offsets for that native reader without retaining ref outputs.
                full,self.entry=self.entry,None
                if x.data_ptr()!=full[b-a:].data_ptr():
                    raise RuntimeError('H3 reference replay lost its residual buffer')
                full[:a].copy_(x[:a] if b-a>=a else x[:a].clone())
                full[a:b].zero_()
                x=full
            elif self.mode=='write':self.ready=True
        return x
