"""CPU-only, per-sample throughput estimates from completed range phases."""
from collections import deque
from dataclasses import dataclass, field
import math
import statistics

MINIMUM_GAIN = .03
PROFILE_LAYERS = (2, 24, 32)


def predicted_ms(heads, total, rates, fixed):
    return max(float(rates[0])*heads+float(fixed[0]),
               float(rates[1])*(total-heads)+float(fixed[1]))


def validated_costs(rates, fixed):
    if rates is None and fixed is None:return None
    if rates is None or fixed is None:raise ValueError('complete dual throughput estimate required')
    if len(rates)!=2 or len(fixed)!=2:raise ValueError('two-device timing required')
    rates=tuple(map(float,rates));fixed=tuple(map(float,fixed))
    if not all(math.isfinite(x) and x>0 for x in rates) or not all(math.isfinite(x) and x>=0 for x in fixed):
        raise ValueError('invalid dual throughput estimate')
    return rates,fixed


def preferred_heads(total, minimum, rates, fixed, *, baseline=None):
    costs=validated_costs(rates,fixed)
    if costs is None:return None
    baseline=total//2 if baseline is None else int(baseline)
    best=min(range(minimum,total-minimum+1),key=lambda h:(predicted_ms(h,total,*costs),abs(2*h-total),h))
    old=predicted_ms(baseline,total,*costs)
    if best==baseline or predicted_ms(best,total,*costs)>old*(1-MINIMUM_GAIN):return None
    return best


def _prefer(heads, total):
    # Omit timing costs. If the old split no longer fits, capacity still wins.
    return {} if heads == total // 2 else dict(attention_preferred_heads=heads)


def measured_route(options, devices, heads, tokens):
    """Use only outcomes of this exact layer, never the preceding block."""
    session = options.get('h3_v100_research_weighted_session')
    if session is None:
        return 'dense'
    recent = getattr(getattr(session, 'switch_cost', None), 'recent', {})
    layer = options.get('v100_h3_block_index')
    pair = [recent.get(d) for d in devices]
    if not all(row and row[:2] == (session.step, layer) and row[2][1] == h
               and row[2][3] == tokens for row, h in zip(pair, heads)):
        return 'unknown'
    if all(row[3] == 'weighted' for row in pair):
        return 'weighted'
    if any(row[3] in ('weighted', 'awaiting_calibration', 'route_headroom') for row in pair):
        return 'mixed'
    return 'dense'


def _supports(row, proposal):
    # Keep each device's compute and transfer samples paired by layer.
    # Only a head-wise return grows with peer width. Do not credit hypothetical
    # savings from shrinking an existing transfer or from a future QKV cache hit.
    p, q = row['split']
    peer = p + q - proposal
    a, b = row['primary_compute_ms'], row['secondary_compute_ms']
    tx, rx = row['primary_transfer_merge_ms'], row['secondary_d2h_ms']
    baseline = max(a + tx, b + rx)
    scale = max(1., peer / q) if row.get('head_return') else 1.
    moved = max(a * proposal / p + tx * scale, b * peer / q + rx * scale)
    return moved < baseline * (1 - MINIMUM_GAIN)


def range_requirements(costs, devices, tokens, total, minimum, options, *, incumbent=None):
    """Timing preferences only. GPU and host feasibility are checked separately."""
    if costs is None:
        return {}
    session = options.get('h3_v100_research_weighted_session')
    policy = getattr(session, 'switch_cost', None)
    if policy is not None or incumbent is not None:
        proposal = preferred_heads(total, minimum, *costs) or total // 2
    if policy is not None:
        keep = policy.retain(session, devices, tokens, total, minimum, proposal, options,
                             lambda h: predicted_ms(h, total, *costs))
        if keep is not None:
            # The ordinary capacity planner already prefers the balanced split.
            if keep == total // 2:
                return {}
            return dict(attention_preferred_heads=keep)
    # Once already away from 50/50, a comparison with 50/50 cannot
    # price a second timing-only move. Keep the old capacity escape.
    if (incumbent is not None and minimum <= incumbent <= total-minimum
            and incumbent != proposal and incumbent != total // 2
            and predicted_ms(proposal, total, *costs) >
                predicted_ms(incumbent, total, *costs) * (1 - MINIMUM_GAIN)):
        return dict(attention_preferred_heads=incumbent,
                    attention_cost_ms_per_head=costs[0], attention_cost_ms_fixed=costs[1])
    return dict(attention_cost_ms_per_head=costs[0], attention_cost_ms_fixed=costs[1])


@dataclass
class TimeBalanceState:
    history: dict = field(default_factory=dict)
    frozen: dict = field(default_factory=dict)
    step: int = -1
    guards: dict = field(default_factory=dict)

    def reset(self):
        self.history.clear();self.frozen.clear();self.guards.clear();self.step=-1

    @staticmethod
    def context(devices,tokens,hidden,sol_route,tau=None,prefix=None,residual_checkpoint=False):
        return tuple(devices)+(int(tokens),int(hidden),bool(sol_route),tau,prefix,bool(residual_checkpoint))

    def observe(self, report):
        if not report.get('pipeline') or report['block'] not in PROFILE_LAYERS:return
        fields=('primary_compute_ms','secondary_compute_ms','primary_transfer_merge_ms','secondary_d2h_ms')
        if not all(math.isfinite(float(report[x])) and float(report[x])>=0 for x in fields):return
        if not all(float(report[x])>0 for x in fields[:2]) or report.get('ranges',0)<4:return
        if len(report['split'])!=2 or min(report['split'])<1:return
        context=tuple(report['cost_context'])
        self.history.setdefault(context,deque(maxlen=9)).append(dict(report, sample_pass=self.step))

    def previous_heads(self, context, total):
        """Only trust a complete, stable set of observations from the last pass."""
        rows = [r for r in self.history.get(tuple(context), ()) if r['sample_pass'] == self.step-1]
        if tuple(r['block'] for r in rows) != PROFILE_LAYERS:
            return None
        split = rows[0]['split']
        if sum(split) == total and all(r['split'] == split for r in rows):
            return split[0]

    def timing_guard(self, context, total, minimum, costs):
        """One soft decision per pass. No device probes or tensor retention."""
        key = (tuple(context), self.step, total, minimum)
        if key in self.guards:
            return self.guards[key]
        current = self.previous_heads(context, total)
        result = (None, False)
        if current is not None and minimum <= current <= total-minimum:
            proposal = preferred_heads(total, minimum, *costs) or total // 2
            if proposal == current:
                result = (current, False)
            else:
                rows = [r for r in self.history[tuple(context)] if r['sample_pass'] == self.step-1]
                votes = {route: sum(r.get('route', 'dense') == route and _supports(r, proposal)
                                    for r in rows) for route in ('dense', 'weighted')}
                result = (current, max(votes.values()) < 2)
        if len(self.guards) >= 32:
            self.guards.pop(next(iter(self.guards)))
        self.guards[key] = result
        return result

    def costs(self, context, step):
        key=(tuple(context),int(step))
        if key in self.frozen:return self.frozen[key]
        records=self.history.get(tuple(context),())
        result=None
        if set(PROFILE_LAYERS).issubset({r['block'] for r in records}):
            rates=(statistics.median(r['primary_compute_ms']/r['split'][0] for r in records),
                   statistics.median(r['secondary_compute_ms']/r['split'][1] for r in records))
            fixed=(statistics.median(r['primary_transfer_merge_ms'] for r in records),
                   statistics.median(r['secondary_d2h_ms'] for r in records))
            result=validated_costs(rates,fixed)
        # A whole denoise step uses one estimate: calibration sees stable head scopes.
        self.frozen[key]=result
        if len(self.frozen)>32:
            self.frozen.pop(next(iter(self.frozen)))
        return result
