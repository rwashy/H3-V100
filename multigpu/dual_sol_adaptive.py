"""Per-device adaptive SOL with native budgets and measured local speed admission."""
from dataclasses import dataclass, field
import logging
import math
import torch
from ..attention.sol_adaptive_policy import AdaptiveBudgetState
from ..attention.sol_adaptive_budget import bounded_equal_budget_route
from .dual_runtime import _fatal_device_failure
from ..attention.sol_calibration import CALIBRATION_LAYERS, _cuda_time, MAX_SAMPLE_RATIO, disqualifies_sol

LOGGER=logging.getLogger('H3V100DualAdaptiveSOL')
TAG='head-local-native-nnz-t2-risk-a15-v1'

class HeadLocalBudgetState(AdaptiveBudgetState):
    last_route_kind='uninitialized'
    last_native_nnz=None

    def _base(self,reason,ops,q,k,v,common):
        self.last_route_kind='base-'+reason
        return super()._base(reason,ops,q,k,v,common)

    def _build_adaptive(self,ops,q,k,v,common,prefix,prior):
        qc,kc,vc,threshold,risk=ops.sol_prepare_with_risk(q,k,v,float(common['tau']),64)
        if not bool(torch.isfinite(vc).all().item()):raise ValueError('nonfinite adaptive V centroids')
        batch,heads,blocks,_=qc.shape
        rows=batch*heads*blocks;words=math.ceil(blocks/32)
        fixed=(rows+1)*4+rows*words*4+kc.numel()*4
        cap=max(128,int(common['memory_limit_mib']))*2**20
        if fixed>cap:raise RuntimeError('head-local fixed metadata cap')
        base_ptr,base_offsets,base_mask=ops.sol_build_route_csr_bitmask_limited(qc,kc,threshold,64,prefix,1,(cap-fixed)//4)
        native_nnz=base_offsets.numel()
        tail=blocks-prefix
        forced=batch*heads*(blocks*blocks-tail*tail+max(0,3*tail-2))
        target=native_nnz-forced
        del base_ptr,base_offsets,base_mask
        selected,info=bounded_equal_budget_route(qc,kc,threshold,prefix,risk=risk,prior_bitmask=prior,
            temperature=self.temperature,variance_alpha=self.variance_alpha,minimum_optional=self.minimum_optional,
            minimum_optional_ratio=self.minimum_optional_ratio,maximum_optional_ratio=self.maximum_optional_ratio,
            prior_logit_bonus=self.prior_logit_bonus,native_optional_nnz=target)
        if info['base_nnz']!=native_nnz:raise RuntimeError('head-local budget changed native SOL NNZ')
        if fixed+native_nnz*4>cap:raise RuntimeError('head-local adaptive metadata cap')
        del qc,threshold,risk
        rowptr,offsets=ops.sol_pack_route_csr(selected,64,0)
        if offsets.numel()!=native_nnz:raise RuntimeError('head-local CSR changed native SOL NNZ')
        mask=ops.sol_pack_route_bitmask(selected)
        del selected
        kc16,vc16=kc.half(),vc.half()
        del kc,vc
        if int(torch.cuda.mem_get_info(q.device)[0])<320*2**20:raise RuntimeError('head-local projection headroom')
        self.last_native_nnz=native_nnz
        self.last_route_kind='adaptive'
        return ((rowptr,offsets,mask,kc16,vc16,offsets.numel()/max(1,rows*blocks)),info)

def _consume_probe(stream):
    device=stream.q.device
    finite=torch.ones((),device=device,dtype=torch.bool)
    try:
        for _start,out,lse in stream:
            finite.logical_and_(torch.isfinite(out).all())
            finite.logical_and_(torch.isfinite(lse).all())
            del out,lse
    finally:stream.close()
    return torch.where(finite,torch.ones((),device=device),torch.full((),float('nan'),device=device))

@dataclass
class CalibratedHeadLocalRouter:
    budget: HeadLocalBudgetState
    minimum_gain: float
    signature: tuple | None=None
    calibration_step: int | None=None
    samples: dict=field(default_factory=dict)
    status: str='calibrating'
    admitted: bool=False
    adaptive_calls: int=0
    base_calls: int=0
    stop_reason: str | None=None

    def reset(self):
        self.budget.reset();self.signature=None;self.calibration_step=None
        self.samples.clear();self.status='calibrating';self.admitted=False
        self.adaptive_calls=self.base_calls=0
        self.stop_reason=None

    def start_stream(self,q,k,v,config):
        from ..attention.sol_range import run_fused_sol_active
        from ..attention.exact_flash_range import make_exact_flash_range_stream
        context=config.get('route_context') or {}
        step=context.get('step_index');block=context.get('block_index')
        common=dict(tau=float(config['tau']),prefix_stop=int(config['prefix_stop']),scale=float(config['scale']),
            stream_output=True,stream_chunk_tokens=int(config['stream_chunk_tokens']),
            memory_limit_mib=int(config['memory_limit_mib']),audio_ranges=tuple(config['audio_ranges']),
            audio_overwrite_active=bool(config['audio_overwrite_active']))
        key=(str(q.device),str(q.dtype),tuple(q.shape),common['tau'],common['prefix_stop'],
             common['stream_chunk_tokens'],common['audio_ranges'],common['audio_overwrite_active'],self.minimum_gain)
        if self.signature!=key:
            self.reset();self.signature=key
        def base():
            self.base_calls+=1
            return run_fused_sol_active(q,k,v,**common)
        def candidate(probe=False):
            return run_fused_sol_active(q,k,v,**common,route_builder=self.budget.build_route,
                route_context=None if probe else context)
        if step is None or block is None:return base()
        step=int(step);block=int(block)
        if self.status=='ready':
            if not self.admitted or step==self.calibration_step:return base()
            result=candidate()
            if self.budget.last_route_kind=='adaptive':self.adaptive_calls+=1
            else:self.base_calls+=1
            return result
        if self.status=='failed':return base()
        # Ready routers above may still earn a benefit on the last step.
        if not config.get('adaptive_future',True):
            self.stop_reason='no-later-step'
            return base()
        if self.calibration_step is None:self.calibration_step=step
        if step!=self.calibration_step or block not in CALIBRATION_LAYERS or block in self.samples:return base()
        try:
            def candidate_probe():
                stream,density=candidate(probe=True)
                if self.budget.last_route_kind.startswith('base-'):
                    # The planner already built an untouched base stream. Hand it to
                    # the consumer once, even on a memory or capability veto.
                    return stream,density
                if self.budget.last_route_kind!='adaptive':
                    stream.close()
                    raise RuntimeError('adaptive preparation bypassed: '+self.budget.last_route_kind)
                return _consume_probe(stream)
            value,candidate_ms=_cuda_time(candidate_probe,q.device)
            if isinstance(value,tuple):
                self.stop_reason=self.budget.last_route_kind
                self.status='failed';self.admitted=False
                self.budget.release_history()
                self.base_calls+=1
                return value
            finite=bool(torch.isfinite(value).all().item());del value
            if not finite:
                self.stop_reason='nonfinite-candidate'
                # Use the single fallback below. A failing base build must propagate.
                raise ValueError('non-finite adaptive calibration result')
            def exact_probe():
                stream=make_exact_flash_range_stream(q,k,v,scale=common['scale'],chunk_tokens=common['stream_chunk_tokens'],
                    audio_ranges=common['audio_ranges'],audio_overwrite_active=common['audio_overwrite_active'])
                return _consume_probe(stream)
            value,exact_ms=_cuda_time(exact_probe,q.device)
            finite=finite and bool(torch.isfinite(value).all().item());del value
            ratio=candidate_ms/max(exact_ms,1e-6)
            self.samples[block]={'candidate_ms':candidate_ms,'exact_ms':exact_ms,'ratio':ratio,'finite':finite}
            if disqualifies_sol(ratio,finite):
                self.stop_reason='sample-veto'
                self.status='ready';self.admitted=False
                self.budget.release_history()
            elif len(self.samples)==len(CALIBRATION_LAYERS):
                ratios=[sample['ratio'] for sample in self.samples.values()]
                self.admitted=all(sample['finite'] for sample in self.samples.values()) and sum(ratios)/len(ratios)<=1-self.minimum_gain and max(ratios)<=MAX_SAMPLE_RATIO
                self.status='ready'
                if not self.admitted:self.budget.release_history()
        except Exception as error:
            if _fatal_device_failure(error):raise
            self.status='failed';self.admitted=False;self.budget.release_history()
            LOGGER.warning('H3 dual adaptive SOL local calibration uses base SOL: device=%s reason=%s',q.device,type(error).__name__)
        return base()

@dataclass
class DualAdaptiveBudgetController:
    min_tokens: int
    minimum_gain: float
    history_limit_mib: int=128
    routers: dict=field(default_factory=dict)
    scopes: dict=field(default_factory=dict)

    def reset(self):
        for router in self.routers.values():router.reset()

    def release_history(self):
        for router in self.routers.values():router.budget.release_history()

    def configs(self,config,primary,secondary,primary_heads,secondary_heads,*,graph_owned=False):
        if not config.get('adaptive_enabled',False):return (dict(config),dict(config))
        total=int(primary_heads)+int(secondary_heads)
        allocations=(self.history_limit_mib*int(primary_heads)//total,)
        quotas=(allocations[0],self.history_limit_mib-allocations[0])
        result=[]
        for device,first,count,quota in ((primary,0,int(primary_heads),quotas[0]),
                                         (secondary,int(primary_heads),int(secondary_heads),quotas[1])):
            key=int(device.index);scope=(first,count,bool(graph_owned))
            if self.scopes.get(key)!=scope:
                previous=self.routers.get(key)
                if previous is not None:previous.reset()
                # Malloc-graph-owned metadata cannot be retained beyond its block.
                budget=HeadLocalBudgetState(min_tokens=max(16000,int(self.min_tokens)),history_limit_mib=0 if graph_owned else quota)
                self.routers[key]=CalibratedHeadLocalRouter(budget,self.minimum_gain)
                self.scopes[key]=scope
            local=dict(config);local['adaptive_router']=self.routers[key]
            result.append(local)
        return tuple(result)
