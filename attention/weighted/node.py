import logging
import math
from functools import lru_cache
from types import SimpleNamespace
from contextvars import ContextVar
import torch
from comfy.patcher_extension import WrappersMP
from .route import make_route, operators, run_weighted_range
from . import route_pack
from . import thin
from .tile_bias import tile_operator
from .admission import Session, probe, route_requirement
from ...quantization.weight_profile import WEIGHT_PROFILE_OPTION_KEY, INT8_CONVROT_PROFILE

LOG = logging.getLogger("H3WeightedSOL")
KEY = "h3_v100_research_weighted_session"
PROFILES = {"Ultra Fast": .0625, "Speed": .25, "Balanced": .3125, "Quality": .34375}
stream_ops = ContextVar("h3_weighted_stream_ops",default=None)

class _NarrowReadout(Exception):
    """Restart an unissued multi-range request at a smaller group count."""


def _small_budget(tokens, prefix, budget):
    # A preview budget below five video keys cannot support this selector.
    return budget < .20 and math.ceil((math.ceil(tokens/64)-math.ceil(prefix/64))*budget)<5

def _fit_readout(b, n, heads, free, count):
    # Only reduce an optional batch, not K/V coverage, the calibration
    # schedule or the head assignment. Never change a running probe.
    if b.mode != "shard" or not b.compact_pack or getattr(b, 'chunk_tokens', 2048) > 2048:
        return False
    groups = b.groups if b.groups is not None else b.readout_group_limit(n)
    if groups < 2:
        return False
    trial = SimpleNamespace(prefix=b.prefix, session=b.session, key=b.key,
                            compact_pack=True, chunk_tokens=getattr(b, "chunk_tokens", 2048),
                            deferred=getattr(b,'deferred',False))
    for limit in range(groups-1, 0, -1):
        trial.groups = limit
        if route_requirement(trial, n, heads) > free:
            continue
        if b.groups is None:
            # The mixed audio/prefix query can arrive before take() has
            # measured the memory for its first full video batch.
            b.group_cap = limit
        else:
            b.groups = limit if limit >= 2 else 0
            if count > limit * 2048:
                raise _NarrowReadout
        return True
    return False


class Readout:
    def __init__(self,stock,b):
        self.stock,self.b = stock,b

    def sol_dense_rect(self,q,k,v,start,count,n,scale):
        b = self.b
        stop = start+count
        first = math.ceil(b.prefix/64)
        cut = min(stop,max(start,first*64))
        dense = self.stock.sol_dense_rect
        if cut == stop:
            return dense(q,k,v,start,count,n,scale)
        with torch.cuda.device(q.device):
            if b.method is None:
                b.key = (q.device.index,q.size(1),b.mode,n,b.prefix,b.grid,b.depth,
                         tuple((x.dtype,x.stride()) for x in (q,k,v)),scale)
                b.method = self.choose(q,k,v,n,scale,count)
            if b.method=="weighted":
                try:
                    if b.route is None:
                        b.route = make_route(q,k,v,b.prefix,b.session.budget,tile_bias=b.session.tile_bias,
                                             deferred=b.deferred)
                    begin,end = cut//64,math.ceil(stop/64)
                    out,lse = run_weighted_range(q,k,v,b.route,scale,first,begin,end-begin)
                    offset = cut-begin*64
                    out = out[:,:,offset:offset+stop-cut]
                    lse = lse[:,:,offset:offset+stop-cut]
                    if cut>start:
                        front,front_lse = dense(q,k,v,start,cut-start,n,scale)
                        out = torch.cat((front,out),dim=2)
                        lse = torch.cat((front_lse,lse),dim=2)
                    self.record(q)
                    return out,lse
                except torch.cuda.OutOfMemoryError:
                    # A completed route is still valid. Only retry a batched
                    # read, before any of its rows have been returned.
                    if (b.mode == "single" and b.route is not None
                            and count > getattr(b, "minimum_chunk_tokens", 64)):
                        # ExactFlashRangeStream owns the cursor and the
                        # bounded halving loop. It will call us on the same
                        # route with fewer queries, without another probe.
                        raise
                    if (b.mode == "shard" and b.route is not None and getattr(b, 'chunk_tokens', 2048) <= 2048
                            and count > 2048 and (b.groups or 0) >= 2):
                        limit = min(b.groups - 1, (count - 1) // 2048)
                        b.groups = limit if limit >= 2 else 0
                        raise _NarrowReadout from None
                    # A partially built prefix concatenation can otherwise
                    # pin its allocations during dense fallback.
                    out = lse = front = front_lse = None
                    b.route = None
                    retry = not b.deferred and thin.eligible(b,n,q.size(1))
                if retry:
                    # Leave the OOM handler before reusing the allocator. The
                    # cursor has not advanced, and no prior output is replayed.
                    b.deferred = True
                    reserve = route_requirement(b,n,q.size(1))
                    if torch.cuda.mem_get_info(q.device)[0] >= reserve:
                        return self.sol_dense_rect(q,k,v,start,count,n,scale)
                b.method = b.session.decisions[b.key] = "candidate_oom"
            self.record(q)
            return dense(q,k,v,start,count,n,scale)

    def record(self,q):
        b = self.b
        if b.recorded != b.method:
            b.session.switch_cost.observe_route(b.key,b.session.step,b.layer,b.method)
            b.recorded = b.method

    def choose(self,q,k,v,n,scale,count=2048):
        b = self.b
        if (not q.is_cuda or torch.cuda.get_device_capability(q.device)!=(7,0)
                or q.ndim!=4 or q.size(0)!=1 or q.size(-1)!=128
                or any(x.shape!=q.shape or x.device!=q.device or x.dtype!=torch.float16 or x.stride(-1)!=1 for x in (q,k,v))
                or not math.isclose(scale,128**-.5,rel_tol=1e-6)):
            return "unsupported_layout"
        p = math.ceil(b.prefix/64)
        if n!=q.size(2) or n!=b.prefix+math.prod(b.grid) or n//64-p<16:
            return "short_or_mismatched_grid"
        if _small_budget(n, b.prefix, b.session.budget):
            return "small_video_budget"
        # Dual QKV workspaces are head-major. Archived token-major slices
        # have a different stride. Other layouts retain the larger budget.
        b.compact_pack = route_pack.verified_layout(q,k,v) and route_pack.available(
            n, q.size(1), b.prefix, b.session.budget, q.device)
        # Short whole-projection calls can keep V as a view of the fused
        # [token, Q|K|V] result. The mask packer sees scores, not this view.
        # Permit timing it without crediting a smaller memory footprint or
        # enabling the deferred-CSR kernel on an unverified stride.
        b.single_strided = False
        if (not b.compact_pack and b.mode == 'single' and b.session.step == 0
                and 2 <= b.layer < 17 and q.size(1) == 56
                and v.stride()[1:] == (128, 3*q.size(1)*128, 1)
                and route_pack.verified_tensor(q) and route_pack.verified_tensor(k)):
            from ...quantization.video_int8_decode import active
            b.single_strided = active() and route_pack.available(
                n, q.size(1), b.prefix, b.session.budget, q.device)
        b.deferred = False
        measuring = False
        def has_room(allow_reclaim):
            reserve = route_requirement(b, n, q.size(1))
            free, total = torch.cuda.mem_get_info(q.device)
            b.route_memory = (free,reserve)
            if free >= reserve:
                return True
            if not measuring and _fit_readout(b, n, q.size(1), free, count):
                return True
            if not measuring and not b.deferred and thin.eligible(b,n,q.size(1)):
                b.deferred = True
                bounded = route_requirement(b,n,q.size(1))
                if bounded >= reserve:
                    b.deferred = False
                else:
                    reserve = bounded
                    b.route_memory = (free,reserve)
                    if free >= reserve or _fit_readout(b,n,q.size(1),free,count):
                        return True
            reclaim = getattr(b, "reserve_route", None)
            if not allow_reclaim or reclaim is None or reserve > total:
                return False
            ok = reclaim(reserve)
            b.route_memory = (torch.cuda.mem_get_info(q.device)[0],reserve)
            return ok and b.route_memory[0]>=reserve

        try:
            def measure():
                nonlocal measuring
                measuring = True
                return probe(self.stock,q,k,v,b,scale,b.session.budget,has_room=has_room)
            return b.session.consider(b.key,b,measure,has_room=has_room)
        except torch.cuda.OutOfMemoryError:
            b.session.decisions[b.key]="candidate_oom"
            return "candidate_oom"

def attach(b,options,mode):
    b.session = options.get(KEY)
    b.int8 = options.get(WEIGHT_PROFILE_OPTION_KEY) == INT8_CONVROT_PROFILE
    b.grid = options.get("v100_sol_h3_video_grid")
    b.prefix = int(options.get("v100_sol_attention_prefix_stop",0))
    b.layer = options.get("v100_h3_block_index")
    b.depth = options.get("v100_h3_block_count",0)
    b.mode,b.method,b.route,b.recorded = mode,None,None,None
    b.deferred = False
    return (b.session is not None and b.grid and b.prefix>=0 and b.layer is not None
            and 0<=b.layer<b.depth and not options.get("v100_h3_token_refiner_attention")
            and not options.get("v100_h3_image_no_audio"))

@lru_cache(maxsize=1)
def install():
    from ...multigpu import dual_attention as dual
    from .. import graph_attention as graph
    from .. import exact_flash_range as exact
    from ...memory.runtime_memory import route_reserver
    batch_type,local_range = dual.ExactVideoBatch,dual._local_range
    class Batch(batch_type):
        def __init__(self,largest,options=None):
            super().__init__(largest,options)
            self.weighted = options is not None and KEY in options and attach(self,options,"shard")
        def readout_group_limit(self, tokens):
            return min(super().readout_group_limit(tokens), getattr(self, 'group_cap', 5))

        def take(self, *args, **kw):
            while True:
                try:
                    return super().take(*args, **kw)
                except _NarrowReadout:
                    # No query was emitted. Each retry strictly decreased
                    # groups. Zero delegates one range to _local_range.
                    if not self.groups:
                        return None
    def ranged(stock,qkv,weight,start,stop,tokens,scale,audio,**kw):
        b = kw.get("video_batch")
        if getattr(b,"weighted",False):
            if b.method is None:
                b.chunk_tokens = stop - start
            stock = Readout(stock,b)
        return local_range(stock,qkv,weight,start,stop,tokens,scale,audio,**kw)
    dual.ExactVideoBatch = graph.ExactVideoBatch = Batch
    dual._local_range = graph._local_range = ranged
    stock_loader = exact.load_sol_ops
    def loader(**kw):
        return stream_ops.get() or stock_loader(**kw)
    exact.load_sol_ops = loader
    class Stream(exact.ExactFlashRangeStream):
        def __iter__(self):
            # The frozen iterator obtains its operator once, before the first yield.
            it = super().__iter__()
            try:
                token = stream_ops.set(self.weighted_ops)
                try:
                    first = next(it,None)
                finally:
                    stream_ops.reset(token)
                if first is not None:
                    yield first
                    del first
                    yield from it
            finally:
                it.close()
                self.weighted_ops = None
    def wrap(stable):
        def readout(original,q,k,v,heads,*args,**kw):
            opts = kw.get("transformer_options") or {}
            if KEY not in opts or q.ndim!=4:
                return stable(original,q,k,v,heads,*args,**kw)
            b = SimpleNamespace(groups=1)
            eligible = attach(b,opts,"single") and q.size(2)==b.prefix+math.prod(b.grid)
            if (eligible and q.is_cuda and q.size(0)==1 and q.size(-1)==128
                    and all(t.shape==q.shape and t.device==q.device and t.dtype==torch.float16
                            and t.stride(-1)==1 for t in (q,k,v))
                    and q.size(2)//64-math.ceil(b.prefix/64)>=16
                    and not _small_budget(q.size(2), b.prefix, b.session.budget)):
                # The full-width branch includes Auto/Dual layers delegated to
                # the primary. A full Flash result cannot participate in calibration.
                from ..flash_attention import SOL_EXACT_RANGE_KEY,SOL_EXACT_RANGE_REQUIRED_KEY
                kw["transformer_options"]={**opts,SOL_EXACT_RANGE_KEY:True,SOL_EXACT_RANGE_REQUIRED_KEY:True}
            result = stable(original,q,k,v,heads,*args,**kw)
            if eligible:
                if type(result) is exact.ExactFlashRangeStream:
                    b.chunk_tokens = result.chunk_tokens
                    b.minimum_chunk_tokens = result.minimum_chunk_tokens
                    b.reserve_route = route_reserver(q.device, opts)
                    result.__class__ = Stream
                    result.weighted_ops = Readout(stock_loader(require_dense=True),b)
            return result
        readout._v100_flash_attention_override = True
        return readout
    return wrap

def patch_weighted(model, mode):
    budget = PROFILES[mode]
    opts = model.model_options["transformer_options"]
    if opts.get("v100_h3_selected_attention_backend") != "flash_attn":
        raise ValueError("Weighted SOL requires the optimized Flash base.")
    try:
        from ..exact_flash_range import load_sol_ops
        load_sol_ops(require_dense=True)
        operators()
        tile_operator()
    except (ImportError, OSError, RuntimeError, AttributeError) as error:
        LOG.warning("Weighted SOL or Spark unavailable. Keeping optimized Flash. %s", type(error).__name__)
        return model
    wrap = install()
    patched = model.clone()
    opts = patched.model_options["transformer_options"]
    if getattr(opts["optimized_attention_override"], "_weighted_research", False):
        raise ValueError("Duplicate weighted SOL on this MODEL.")
    override = wrap(opts["optimized_attention_override"])
    override._weighted_research = True
    opts["optimized_attention_override"] = override
    opts["v100_h3_weighted_budget"] = budget

    def outer(executor, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None,
              disable_pbar=False, seed=None, **kwargs):
        options = executor.class_obj.model_options["transformer_options"]
        session = Session(budget, tile_bias=True, steps=len(sigmas)-1)
        if KEY in options:
            raise RuntimeError("Nested H3 weighted SOL sampler on the same branch.")
        options[KEY] = session

        def after(i, x0, *args, **kw):
            session.step = i + 1
            if callback:
                return callback(i, x0, *args, **kw)

        try:
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, after, disable_pbar, seed, **kwargs)
        finally:
            options.pop(KEY, None)
    patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, KEY, outer)
    if hasattr(WrappersMP, 'SAMPLER_SAMPLE'):
        from ...memory.euler_lifetime import bounded_euler
        patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, KEY, bounded_euler)
    return patched
