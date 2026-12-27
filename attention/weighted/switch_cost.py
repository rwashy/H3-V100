"""Sample-local estimates for timing-only changes of a calibrated dual SOL split."""
import math
from statistics import mean

# Require the timing planner's 3% margin *after* paying for SOL calibration.
# This is a soft timing preference. Memory admission always has priority.
NET_GAIN = .03
# Margin for an uncalibrated split. In addition to measured probe
# cost, allow for shard relocation and uncertainty in predicting a new layout.
COLD_NET_GAIN = .05


def _target_key(key, heads):
    """Predict only the price of a known contiguous shard, never its admission."""
    layouts = key[7]
    if not layouts or any(len(s) != 4 or s[0] != key[1]*s[1] for _, s in layouts):
        return None
    target = tuple((dtype,(heads*strides[1],*strides[1:])) for dtype,strides in layouts)
    return (key[0],heads,*key[2:7],target,key[8])


def _scope(key):
    # Batch size is one. Its stride changes with the head count. Head, row
    # and channel strides, dtype and the exact SOL geometry still have to match.
    _, _, mode, n, prefix, grid, depth, layouts, scale = key
    return (mode, n, prefix, grid, depth,
            tuple((dtype, strides[1:]) for dtype, strides in layouts), scale)


class SplitCost:
    """Keep only scalar measurements and keys. Never copy SOL decisions between shards."""

    def __init__(self, steps):
        self.steps = steps
        self.timings = {}
        self.waited = {}
        self.recent = {}
        self.executed = {}
        self.frozen = {}

    def observe_probe(self, key, band, flash, sparse, elapsed_ms):
        if self.steps and len(key) == 9 and key[2] == "shard":
            self.timings.setdefault(key, {})[band] = (flash, sparse, elapsed_ms)

    def observe_route(self, key, step, layer, method):
        if not self.steps or key[2] != "shard" or method == "protected":
            return
        if method == "awaiting_calibration":
            self.waited.setdefault(key, set()).add(layer)
        device = key[0]
        self.recent[device] = (step, layer, key, method)
        self.executed.setdefault((device, key[3:7]), set()).add(step)

    def _estimate(self, keys):
        rows = [self.timings.get(k, {}) for k in keys]
        if any(set(r) != {0, 1, 2} for r in rows):
            return None
        if not all(0 < v < math.inf for r in rows for t in r.values() for v in t):
            return None
        # Probe measurements on the two GPUs overlap. Charge the slower
        # shard per depth band, plus lost sparse savings on the waiting layers.
        def critical(band, index):
            return max(r[band][index] for r in rows)
        delta = mean(critical(b, 0) - critical(b, 1) for b in range(3))
        probes = sum(critical(b, 2) for b in range(3))
        wait = max(len(self.waited.get(k, ())) for k in keys)
        if delta <= 0 or not wait:
            return None
        return probes, delta, wait

    def retain(self, session, devices, tokens, total, minimum, proposal, options, predict):
        """Return a soft preference or None to leave the native planner unchanged."""
        step = session.step
        depth = options.get("v100_h3_block_count")
        layer = options.get("v100_h3_block_index")
        grid = options.get("v100_sol_h3_video_grid")
        prefix = options.get("v100_sol_attention_prefix_stop", 0)
        if (not self.steps or not 0 < step < self.steps or not grid or not depth
                or layer is None or not 0 <= layer < depth or tokens != prefix + math.prod(grid)
                or options.get("v100_h3_token_refiner_attention") or options.get("v100_h3_image_no_audio")):
            return None
        shape = (tokens, prefix, tuple(grid), depth)
        scope = (step, devices, shape, total, minimum, proposal)
        if scope in self.frozen:
            return self.frozen[scope]
        # A later layer must not switch preferences mid-step, even if a new
        # pair has just finished calibration or a capacity override intervenes.
        self.frozen[scope] = None
        pair = [self.recent.get(d) for d in devices]
        if (not all(pair) or pair[0][:2] != pair[1][:2] or pair[0][0] >= step
                or any(r[3] != "weighted" for r in pair)):
            return None
        keys = [r[2] for r in pair]
        current = keys[0][1]
        if (current == proposal or current + keys[1][1] != total
                or min(current, total-current) < minimum or keys[0][3:7] != shape
                or _scope(keys[0]) != _scope(keys[1])
                or any(session.decisions.get(k) != "weighted" for k in keys)):
            return None
        # If both destination shards have already earned approval, switching
        # does not require a probe. A partial or failed pair is not a free hit.
        # consider() will still check the actual keys, memory and route at use.
        target = tuple(_target_key(k,h) for k,h in zip(keys,(proposal,total-proposal)))
        warm = all(k is not None and session.decisions.get(k) == "weighted" for k in target)
        if warm:
            probes, delta, wait = 0., 0., 0
        else:
            estimate = self._estimate(keys)
            if estimate is None:
                self.frozen[scope] = current
                return current
            probes, delta, wait = estimate
        protected = {0, 1, depth*4//5, depth-1}
        def count(start):
            return sum(i not in protected for i in range(start, depth))
        # Account for skipped sampler steps using this geometry's actual
        # execution fraction. The current step is already executing.
        active = set.intersection(*(self.executed.get((d, shape), set()) for d in devices))
        ratio = sum(i < step for i in active) / step
        future = (self.steps-step-1) * count(0) * ratio
        remaining = count(layer) + math.floor(future)
        baseline = predict(current)
        benefit = (baseline - predict(proposal)) * remaining
        charge = probes + min(remaining, wait) * delta
        if not (0 < baseline < math.inf and math.isfinite(benefit) and math.isfinite(charge)):
            return None
        # The native threshold compares the best proposal with 50/50. When
        # leaving a known fast split, compare with that split instead.
        margin = baseline * remaining * (NET_GAIN if warm else COLD_NET_GAIN)
        keep = benefit - charge <= margin
        if keep:
            self.frozen[scope] = current
        return self.frozen[scope]
