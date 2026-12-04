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


@dataclass
class TimeBalanceState:
    history: dict = field(default_factory=dict)
    frozen: dict = field(default_factory=dict)
    step: int = -1

    def reset(self):
        self.history.clear();self.frozen.clear();self.step=-1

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
        self.history.setdefault(context,deque(maxlen=9)).append(dict(report))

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
