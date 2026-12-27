"""Weak audio prediction on EasyCache hits. No video prediction or gate changes."""
from __future__ import annotations
import math
from .h3_easycache import CACHE_CHUNK_ELEMENTS, H3EasyCacheState

def _time(sigma, shift):
    return sigma / (shift + (1. - shift) * sigma)

def _alpha(now, latest, older, shift):
    if None in (now, latest, older) or not 0 <= now < latest < older <= 1:
        return 0.
    try:
        shift = float(shift)
    except (TypeError, ValueError):
        return 0.
    if not math.isfinite(shift) or not 0 < shift < 1.e4:
        return 0.
    i, j, k = (_time(s, shift) for s in (now, latest, older))
    return min(1.5, .25 * (j - i) / (k - j)) if k - j > 1.e-8 else 0.

class ForecastState(H3EasyCacheState):
    def __post_init__(self):
        super().__post_init__()
        self.latest = {}
        self.older_audio = {}
        self.last_forecast = {}

    def _clear_prediction_tensors(self):
        super()._clear_prediction_tensors()
        self.latest.clear()
        self.older_audio.clear()
        self.last_forecast.clear()

    def _begin_sigma(self, sigma):
        super()._begin_sigma(sigma)
        self.last_forecast.clear()

    def _drop_uuid_caches(self, uuids):
        # Only a real refresh advances history. Never retain the old video.
        for key in uuids:
            self.older_audio.pop(key, None)
            entry = self.caches.get(key)
            last = self.latest.pop(key, None)
            if entry is not None and last is not None:
                self.older_audio[key] = (last, entry.audio_fp32)
        return super()._drop_uuid_caches(uuids)

    def _history_fits(self, video_output, audio_output, video_input, uuids):
        # Conservative upper bound on the base update plus optional audio scratch.
        total = sum(v.storage_bytes for v in self.caches.values())
        total += sum(a.numel() * a.element_size() for _, a in self.older_audio.values())
        group = self.int8_group_size if self.video_storage == 'int8' else 1
        padded = video_output.numel() + (group - 1) * len(uuids)
        total += padded * max(2., 1. + 4. / group)
        total += min(padded, max(CACHE_CHUNK_ELEMENTS, group)) * (20. + 12. / group)
        for v in (video_input, video_output):
            if not v.is_contiguous():
                total += v.numel() * v.element_size()
        total += audio_output.numel() * 4 * 5
        return total <= self.memory_limit_mib * 1024 * 1024

    def _cache_outputs(self, video_output, audio_output, video_input, audio_input, uuids):
        now = float(self.current_sigma_key) if self.current_sigma_key else None
        if (now is None or len(set(uuids)) != len(uuids)
                or not self._history_fits(video_output, audio_output, video_input, uuids)):
            self.older_audio.clear()
            self.latest.clear()
            return super()._cache_outputs(video_output, audio_output, video_input, audio_input, uuids)
        result = super()._cache_outputs(video_output, audio_output, video_input, audio_input, uuids)
        if result is None:
            self.older_audio.clear()
            self.latest.clear()
            return None
        for key in uuids:
            prev = self.older_audio.get(key)
            current = self.caches[key].audio_fp32
            if prev is not None and (prev[0] <= now or prev[1].shape != current.shape
                                     or prev[1].device != current.device):
                self.older_audio.pop(key)
            self.latest[key] = now
        extra = sum(a.numel() * a.element_size() for _, a in self.older_audio.values())
        return result[0] + extra, result[1] + extra

    def _write_audio(self, dst, source, key, options):
        now = float(self.current_sigma_key) if self.current_sigma_key else None
        shift = (options or {}).get('minimax_h3_sigma_shift_video', 12.)
        older, prev = self.older_audio.get(key, (None, None))
        alpha = _alpha(now, self.latest.get(key), older, shift)
        current = self.caches[key].audio_fp32
        if alpha and source.shape == current.shape and source.device == current.device:
            # Keep the original FP32 order and round once, directly into the output.
            residual = current + alpha * (current - prev)
            dst.copy_(source.float() + residual)
        else:
            alpha = 0.
            super()._write_audio(dst, source, key, options)
        self.last_forecast[key] = (alpha, 0.)
