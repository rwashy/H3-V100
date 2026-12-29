"""Measure real readout and route preparation against exact Flash per head shard."""
import math
import time
from statistics import mean
import torch
from .route import RANK_ROWS, make_route, run_weighted_range
from .switch_cost import SplitCost

def route_workspace_bytes(tokens, heads, prefix, budget, *, readout_blocks=160, tile_bias=True,
                          compact=False, probing=True):
    """Peak of selection and packed readout, after QKV is live."""
    blocks = math.ceil(tokens / 64)
    prefix_blocks = math.ceil(prefix / 64)
    video = blocks - prefix_blocks
    # The high/low split preserves this exact number of entries, including
    # the average-budget middle row for odd group sizes.
    entries = video * (prefix_blocks + math.ceil(video * budget))
    csr = 4 * (entries + blocks + 1)
    ranking = 32 * min(RANK_ROWS, video) * blocks
    # Only the optional Spark correction needs dense per-range bias buffers.
    bias = 12 * min(readout_blocks, blocks) * blocks if tile_bias else 0
    masks_and_centroids = 2 * blocks * blocks + 4096 * blocks
    per_head = masks_and_centroids + max(ranking, csr + bias)
    if compact:
        # Count only allocations that can coexist, including the first full
        # readout while the complete CSR is resident. All sizes are per head.
        bitmap = 4 * blocks * math.ceil(blocks / 32)
        anchor = 5120 * blocks  # FP32 partial reduction, including slack
        select = bitmap + ranking + 2048 * blocks
        prepare = bitmap + 3072 * blocks  # K/V, stats and converted moments
        rows = min(readout_blocks, blocks) * 64
        # Output/LSE and the temporaries used to check the entire sampled
        # range for finite values are live together during calibration.
        read_work = rows * (128 * 2 + 4) + bias
        if probing:
            read_work = max(read_work, rows * (128 * 8 + 4))
        read = bitmap + csr + 1536 * blocks + read_work
        per_head = max(anchor, select, prepare, read)
    return 256 * 2**20 + heads * per_head

def route_requirement(b, tokens, heads):
    """Budget for the maximum of calibration and production query ranges."""
    groups = getattr(b, "groups", None)
    # An audio/prefix range may arrive before the video batch is sized.
    # Once sized it can only shrink, never grow.
    if groups is None:
        limit = getattr(b, "readout_group_limit", None)
        groups = limit(tokens) if limit is not None else 5
    rows = max(1, groups) * 32
    chunk = getattr(b, "chunk_tokens", 2048)
    # A non-aligned query range can intersect an extra 64-token block.
    rows = max(rows, math.ceil(chunk / 64) + int(chunk % 64 != 0))
    if getattr(b,'deferred',False):
        from .thin import workspace
        return workspace(tokens, heads, b.prefix, b.session.budget, rows,
                         b.key not in b.session.decisions, b.key[7][0][1][1]==128)
    return route_workspace_bytes(tokens, heads, b.prefix, b.session.budget,
                                 readout_blocks=rows, tile_bias=b.session.tile_bias,
                                 compact=getattr(b, "compact_pack", False),
                                 probing=getattr(b,"key",None) not in getattr(b.session,"decisions",{}))

def timed(fn):
    start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    result = fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end), result

MEAN_LIMIT = .95
SAMPLE_LIMIT = 1.02

def high_exact_share(tokens, heads, prefix, budget):
    """Preflight the SM70 compact Spark path on the measured unbatched geometry.

    Mandatory prefix keys and each row's mean video budget are both exact work.
    Do not generalize this cost floor to longer sequences or other head splits.
    """
    if not (4096 <= tokens <= 38836 and heads in (27, 28, 29, 56)
            and (budget == .0625 or .20 <= budget <= .375) and 0 <= prefix < tokens):
        return False
    blocks, leading = math.ceil(tokens/64), math.ceil(prefix/64)
    if tokens//64 - leading < 16:
        return False
    exact = leading + math.ceil((blocks-leading)*budget)
    return 100*exact >= 55*blocks

def retry_prep_worthwhile(flash, readout, prep, spike=False):
    """Only a first-band veto that could be explained by a large setup cost."""
    return (all(math.isfinite(x) and x > 0 for x in (flash, readout, prep))
            and (readout < flash or spike) and readout + prep > SAMPLE_LIMIT * flash
            and prep >= .10 * flash)

def _hd_scope(key, b):
    s = b.session
    return (FIRST_HD_ENABLED and s.step == 0 and s.tile_bias and s.budget in (.0625, .25, .3125)
            and b.depth == 50 and b.layer == 2
            and len(key) == 9 and key[2] == 'shard' and key[3] >= 131072
            and key[3] == key[4] + math.prod(key[5]) and key[6] == b.depth
            and getattr(b, 'compact_pack', False))

def _check_hot_prep(b, row, spans, again, build, has_room):
    """For an isolated HD prep stall, confirm with one more real build.

    Both sparse query spans must be fast, with no corrected readout. Bound
    repeat work by the Flash estimate, and use the slower of the hot builds.
    A failed confirmation leaves the ordinary three-band recovery in place.
    """
    flash, prep = row['flash_ms'], row['prep_ms']
    if (not _hd_scope(b.key, b) or row.get('first_corrected') or spans is None
            or prep < .5 * flash or prep < 8 * again
            or not all(math.isfinite(x) and x > 0 for x in spans)):
        return None
    first, second, factor = spans
    worst = 2 * max(first, second) * factor
    if (worst + again > FIRST_HD_LIMIT * flash or again > .025 * flash
            or max(first, second) > 1.25 * min(first, second) or not has_room(False)):
        return None
    confirm, tmp = timed(build)
    del tmp
    if not math.isfinite(confirm) or confirm <= 0:
        row['status'] = 'invalid_confirmation'
        return False
    slow = max(again, confirm)
    row.update(confirm_ms=confirm, worst_ratio=(worst + slow) / flash)
    if (slow > 1.25 * min(again, confirm) or 8 * slow > prep or slow > .025 * flash
            or worst + slow > FIRST_HD_LIMIT * flash):
        return None
    row['status'] = 'confirmed_hot'
    b.session.confirmed_hot.add(b.key)
    return slow

def check_first_prep(b, flash, readout, prep, valid, build, has_room, *, spans=None, repeat_first=None):
    # A fresh process can pay for both selection and the first sparse range.
    # The second range is only a hint to retry, never a replacement timing.
    s = b.session
    raw = readout + prep
    spike = False
    if spans is not None and repeat_first is not None:
        first, second, factor = spans
        spike = (all(math.isfinite(x) and x > 0 for x in spans)
                 and first > 1.25*second and 2*second*factor < MEAN_LIMIT*flash)
    if not (valid and 3*b.layer < b.depth and not s.samples.get(b.key)
            and retry_prep_worthwhile(flash, readout, prep, spike)):
        return raw, valid
    row = dict(device=b.key[0], heads=b.key[1], step=s.step, layer=b.layer,
               flash_ms=flash, readout_ms=readout, prep_ms=prep,
               original_ratio=raw/flash, status="headroom")
    s.prep_rechecks.append(row)
    if not has_room(False):
        return raw, valid
    start = time.perf_counter()
    try:
        again, tmp = timed(build)
        if (spike and 0 < 2*again <= prep and readout + again > MEAN_LIMIT*flash):
            ms,ok = repeat_first(tmp)
            if not ok or not math.isfinite(ms) or ms <= 0:
                row["status"] = "invalid_readout"
                return raw, False
            row.update(first_ms=first, second_ms=second, repeat_first_ms=ms, factor=factor)
            if 1.25*ms <= first:
                readout = (ms + second) * factor
                row["first_corrected"] = True
        del tmp
        if (math.isfinite(again) and 0 < 2 * again <= prep
                and readout + again <= FIRST_HD_LIMIT * flash and not spike):
            row.update(repeat_ms=again, repeat_ratio=(readout+again)/flash)
            confirmed = _check_hot_prep(b, row, spans, again, build, has_room)
            if confirmed is False:
                return raw, False
            if confirmed is not None:
                return readout + confirmed, valid
    except torch.cuda.OutOfMemoryError:
        row["status"] = "oom"
        raise
    finally:
        row["wall_ms"] = (time.perf_counter()-start)*1e3
    if not math.isfinite(again) or again <= 0:
        row["status"] = "invalid"
        return raw, False
    row.update(repeat_ms=again, repeat_ratio=(readout+again)/flash)
    if 2*again > prep or readout + again > SAMPLE_LIMIT * flash:
        row["status"] = "unconfirmed"
        return raw, valid
    # A recovered first sample has to pass the full three-band test.
    row["status"] = "corrected"
    s.recovered.add(b.key)
    return readout + again, valid

def _confirm_setup(b, flash, readout, prep, valid, spans, build, has_room):
    # A moderate one-off route setup can delay both shards for 14 layers.
    # Retry only if the readout alone can qualify. Keep the original sample
    # for final admission and for the later two depth probes.
    if (not valid or not _hd_scope(b.key,b) or b.session.samples.get(b.key)
            or not all(math.isfinite(x) and x > 0 for x in (flash,readout,prep,*spans))
            or not .02*flash <= prep <= .06*flash
            or not readout < FIRST_HD_LIMIT*flash < readout+prep <= .75*flash
            or max(spans)>1.1*min(spans) or not has_room(False)):
        return
    times=[]
    try:
        for _ in range(2):
            ms,route=timed(build)
            del route
            if (not math.isfinite(ms) or ms<=0 or ms*2>prep or ms>.025*flash
                    or readout+ms>FIRST_HD_LIMIT*flash):
                return
            times.append(ms)
    except torch.cuda.OutOfMemoryError:
        return
    if max(times)<=1.25*min(times):
        b.session.hot_first[b.key]=((readout+max(times))/flash,*times)

def _single_layout(b):
    return getattr(b, 'compact_pack', False) or getattr(b, 'single_strided', False)

def _mid_shard(b):
    # A mid-length split needs independent evidence on both devices. Never
    # extend the large-grid setup correction to shorter calls.
    return (getattr(b,'int8',False) and FIRST_HD_ENABLED and b.mode == 'shard'
            and b.session.step == 0 and b.session.tile_bias and b.layer == 2
            and b.depth == 50 and b.session.budget in (.0625,.25,.3125,.34375)
            and len(b.key) == 9 and 65536 <= b.key[3] < 131072
            and b.key[3] == b.prefix + math.prod(b.grid)
            and b.compact_pack and not b.deferred)

def _single_scope(b):
    s = b.session
    return (b.mode == 'single' and s.step == 0 and b.layer == 2 and b.depth == 50
            and s.tile_bias and _single_layout(b)
            and b.key[1] == 56 and s.budget in (.0625, .25, .3125, .34375)
            and b.key[3]//64 - math.ceil(b.prefix/64) >= (96 if s.budget == .0625 else 128))

def _single_spans_ok(dense, sparse, prep, factor):
    # Charge the full build to each independent full-length estimate. Do
    # not let a slow first Flash window hide a marginal second comparison.
    return (len(dense) == len(sparse) == 2
            and all(0 < t < math.inf for t in (*dense, *sparse, prep, factor))
            and max(dense) <= 1.25*min(dense) and max(sparse) <= 1.25*min(sparse)
            and all(x + prep/(2*factor) <= FIRST_HD_LIMIT*y for x,y in zip(sparse,dense)))

def _confirm_single(b, dense, sparse, prep, factor, has_room, replay):
    # A cold kernel can distort one of the two windows. Only remeasure
    # a strong, noisy candidate. Keep the original sample for final admission.
    if (b.key in b.session.recovered or b.session.samples.get(b.key)
            or len(dense) != 2 or len(sparse) != 2
            or not all(0 < t < math.inf for t in (*dense,*sparse,prep,factor))
            or (max(dense)<=1.25*min(dense) and max(sparse)<=1.25*min(sparse))
            or sum(sparse)+prep/factor > FIRST_HD_LIMIT*sum(dense)
            or min(sparse)+prep/(2*factor) > FIRST_HD_LIMIT*min(dense)):
        return False
    from ...quantization.video_int8_decode import active
    if not active() or not has_room(False):
        return False
    # No eviction or workspace growth. The fresh route is freed before
    # production. Never count a cold Flash sample as the new baseline.
    return replay()

def probe(stock,q,k,v,b,scale,budget,*,has_room=None):
    n = q.size(2)
    first = math.ceil(b.prefix/64)
    full = n//64-first
    groups = b.groups or 1
    blocks = min(groups*32,max(1,full//4))
    def build():
        return make_route(q,k,v,b.prefix,budget,tile_bias=b.session.tile_bias,
                          deferred=getattr(b,'deferred',False))
    prep,route = timed(build)
    flash = sparse = 0.
    sparse_spans = []
    single = has_room is not None and _single_scope(b)
    mid = has_room is not None and _mid_shard(b)
    dense_spans = []
    valid = True
    for j,offset in enumerate(((full-blocks)//4,3*(full-blocks)//4)):
        start = first+offset
        funcs = (lambda:stock.sol_dense_rect(q,k,v,start*64,blocks*64,n,scale),
                 lambda:run_weighted_range(q,k,v,route,scale,first,start,blocks))
        for which in ((0,1) if (j+b.layer)%2==0 else (1,0)):
            ms,(out,lse) = timed(funcs[which])
            if which:
                sparse += ms
                sparse_spans.append(ms)
                finite = torch.isfinite(out).all()
                if single or mid:
                    finite = finite & torch.isfinite(lse).all()
                valid = valid and bool(finite)
            else:
                flash += ms
                if single or mid:
                    dense_spans.append(ms)
            del out,lse
    factor = (n-first*64)/(2*blocks*64)
    del route
    flash *= factor
    sparse *= factor
    if has_room is None:
        return flash,prep+sparse,valid
    def repeat_first(prepared):
        # Match the exact query offset and row count of the original first span.
        lo = first + (full-blocks)//4
        ms,(out,lse) = timed(lambda:run_weighted_range(q,k,v,prepared,scale,first,lo,blocks))
        return ms, bool(torch.isfinite(out).all()) and bool(torch.isfinite(lse).all())
    estimate,valid = check_first_prep(b, flash, sparse, prep, valid, build, has_room,
                                      spans=(*sparse_spans,factor), repeat_first=repeat_first)
    _confirm_setup(b,flash,sparse,prep,valid,sparse_spans,build,has_room)
    if mid:
        b.mid_first_ok = (valid and _single_spans_ok(dense_spans,sparse_spans,prep,factor)
                          and max(sparse_spans)+prep/(2*factor) <= .50*min(dense_spans))
    if single:
        b.single_first_ok = valid and _single_spans_ok(dense_spans,sparse_spans,prep,factor)
        if valid and not b.single_first_ok:
            def replay():
                nonlocal valid
                again, fresh = timed(build)
                d, s = [], []
                for offset in ((full-blocks)//4,3*(full-blocks)//4):
                    lo = first+offset
                    ms,(out,lse) = timed(lambda:stock.sol_dense_rect(q,k,v,lo*64,blocks*64,n,scale))
                    d.append(ms)
                    del out,lse
                    ms,(out,lse) = timed(lambda:run_weighted_range(q,k,v,fresh,scale,first,lo,blocks))
                    if not bool(torch.isfinite(out).all() & torch.isfinite(lse).all()):
                        valid = False
                        return False
                    s.append(ms)
                    del out,lse
                return (0 < again < math.inf and
                        _single_spans_ok(d,s,max(prep,again),factor) and
                        max(s)+max(prep,again)/(2*factor) <= FIRST_HD_LIMIT*min(*d,*dense_spans))
            b.single_first_ok = _confirm_single(b,dense_spans,sparse_spans,prep,factor,has_room,replay)
    return flash,estimate,valid

# Only strong, consistent measurements qualify before the final depth band.
# The lower of the two speedups must still be >=20% after one observed spread.
EARLY_MAX_COST_RATIO = 0.80

FIRST_HD_ENABLED = True
FIRST_HD_LIMIT = .70

def first_hd_candidate(key, b, ratio):
    """Probe on the real dual shards. No extra CUDA work, eviction or waiting."""
    s = b.session
    # A peer may still be confirming. Check all rechecks at use time.
    if getattr(b,'mid_first_ok',False) and _mid_shard(b):
        return (0 < ratio <= .50 and key not in s.recovered and not s.prep_rechecks)
    return (_hd_scope(key,b) and key not in s.recovered and 0 < ratio <= FIRST_HD_LIMIT)

def early_worthwhile(first, second):
    return (0 < first and 0 < second and math.isfinite(first) and math.isfinite(second)
            and max(first, second) + abs(first - second) <= EARLY_MAX_COST_RATIO)


class Session:
    def __init__(self,budget,tile_bias=False,*,steps=None):
        self.budget = budget
        self.switch_cost = SplitCost(steps)
        self.tile_bias = tile_bias
        self.step = 0
        self.samples = {}
        self.decisions = {}
        self.failed_reclaim = {}
        self.first_probe_step = {}
        self.provisional = {}
        self.prep_rechecks = []
        self.confirmed_hot = set()
        self.recovered = set()
        self.first_hd = {}
        self.hot_first = {}
        self.early_rescue = set()
        self.single_first = set()

    def _confirmed_pair_ok(self):
        if (self.step != 0
                or len(self.first_hd)!=2 or len(self.prep_rechecks)!=len(self.confirmed_hot)
                or not self.confirmed_hot.issubset(self.first_hd)
                or any(r.get('status')!='confirmed_hot' for r in self.prep_rechecks)):
            return False
        a,c = tuple(self.first_hd)
        return (a[0]!=c[0] and a[1]+c[1]==56 and a[2:7]==c[2:7] and a[8]==c[8]
                and all(k not in self.decisions for k in (a,c)))

    def _pair_ready(self, key, b):
        return (2 < b.layer < 17 and getattr(b,'compact_pack',False) and key in self.first_hd
                and self._confirmed_pair_ok() and all(len(self.samples[k])==1 for k in self.first_hd))

    def _early_layer(self, key, b, band, has_room):
        # A failed space check describes only this layer. Never erase a valid
        # speed sample or disable its peer. An actual allocation error,
        # nonfinite probe or measured slowdown still vetoes this key.
        if has_room(False):
            return "weighted"
        room = getattr(b, "route_memory", None)
        if (key[2] != "single" or not getattr(b, "deferred", False)
                or not room or getattr(b, "reserve_route", None) is None
                or self.samples[key][0] > FIRST_HD_LIMIT):
            return "route_headroom"
        free, reserve = room
        # Only bridge a small shortfall after the normal, narrower paths
        # have failed. Never borrow the guard or count reclaimable pages.
        token = (key, self.step, band)
        if not (0 < reserve-free <= reserve//4) or token in self.early_rescue:
            return "route_headroom"
        self.early_rescue.add(token)
        # The existing owner can trim idle blocks and release only unpinned
        # pages. has_room reads back actual driver free memory after recovery.
        return "weighted" if has_room(True) else "route_headroom"

    def consider(self,key,b,measure,*,has_room):
        if b.layer in (0,1,b.depth*4//5,b.depth-1):
            return "protected"
        decision = self.decisions.get(key)
        if decision is not None and decision != "weighted":
            return decision
        # Keep this veto local to the current shape and layout.
        if (decision is None and not self.samples.get(key) and self.tile_bias
                and _single_layout(b)
                and len(key)==9 and key[2] in ("shard", "single")
                and high_exact_share(key[3], key[1], key[4], self.budget)):
            return "dense_share"
        samples = self.samples.setdefault(key,{})
        band = min(2,b.layer*3//b.depth)
        if decision is None and band in samples:
            if band == 0 and key in self.single_first:
                if (self.step == 0 and b.layer > 2
                        and _single_layout(b) and len(samples) == 1):
                    return self._early_layer(key,b,band,has_room)
                return "awaiting_calibration"
            if band == 0 and self._pair_ready(key,b):
                return self._early_layer(key,b,band,has_room)
            # Never promote a provisional call to a cached decision. The final
            # band must run the same probe as before, even after early successes.
            trial = self.provisional.get(key)
            if (band == 1 and trial is not None and trial[0] == self.step
                    and b.layer > trial[1]):
                return self._early_layer(key,b,band,has_room)
            return "awaiting_calibration"
        # Retry a failed eviction at most once per depth band and sampling step.
        # Always allow a later layer to proceed if space has become available.
        attempt = (self.step, band)
        if not has_room(self.failed_reclaim.get(key) != attempt):
            self.failed_reclaim[key] = attempt
            return "route_headroom"
        if decision == "weighted":
            return decision
        if band > 0:
            self.single_first.discard(key)
        start = time.perf_counter()
        flash,sparse,finite = measure()
        samples[band] = sparse/max(flash,1e-9)
        if not finite or not (0 < flash < math.inf and 0 < sparse < math.inf):
            self.decisions[key] = "nonfinite_candidate"
        elif samples[band] > SAMPLE_LIMIT:
            # First-band outliers already had the existing bounded retry inside
            # measure(). No later depth band can repair this worst-case limit.
            self.decisions[key] = "insufficient_gain"
        elif len(samples)==3:
            self.decisions[key] = ("weighted" if mean(samples.values())<=MEAN_LIMIT and max(samples.values())<=SAMPLE_LIMIT else "insufficient_gain")
        elif band == 0 and key not in self.recovered:
            self.first_probe_step[key] = self.step
            if (getattr(b, 'single_first_ok', False) and _single_scope(b)
                    and samples[0] <= FIRST_HD_LIMIT):
                self.single_first.add(key)
            early_ratio = self.hot_first.get(key,(samples[band],))[0]
            if first_hd_candidate(key,b,early_ratio):
                self.first_hd[key]=early_ratio
        elif (band == 1 and self.first_probe_step.get(key) == self.step
              and early_worthwhile(samples[0], samples[1])
              and (key not in self.confirmed_hot or self._confirmed_pair_ok())):
            self.provisional[key] = (self.step, b.layer)
        if key in self.decisions:
            self.first_probe_step.pop(key, None)
            self.provisional.pop(key, None)
        elapsed = time.perf_counter()-start
        self.switch_cost.observe_probe(key,band,flash,sparse,elapsed*1000)
        return self.decisions.get(key,"awaiting_calibration")





