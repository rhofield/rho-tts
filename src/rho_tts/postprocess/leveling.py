"""Phrase levelling: bring every phrase of a take to one speech level, without riding the gain inside words.

Generated takes drift in loudness: an opening comes out hot, a long
sentence fades. A compressor or ``loudnorm`` fixes that by riding the gain
continuously, which flattens pauses and lifts the noise between words. This
measures each phrase (speech between pauses) in chunks of about ``chunk_s``
and glides a bounded gain between chunk centres, so loudness evens out with
no audible pumping.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .base import Step, register

HOP_S = .02


def phrases(db, floor, *, gap_s=.12, min_phrase_s=.8, noise_margin_db=6.0):
    """[(first, last + 1)] frames of each phrase: speech runs split at pauses of ``gap_s``.

    Speech is frames over ``floor`` and, when the 5th-percentile frame sits
    near the floor (room noise), ``noise_margin_db`` clear of it. Runs shorter
    than ``min_phrase_s`` join their nearer neighbour.
    """
    noise = float(np.percentile(db, 5))
    threshold = max(floor, noise + noise_margin_db) if noise < floor + 3 else floor
    speech = np.flatnonzero(db > threshold)
    if not len(speech):
        return []
    gap = int(gap_s / HOP_S)
    splits = np.flatnonzero(np.diff(speech) > gap)
    runs = [[int(a), int(b) + 1] for a, b in zip(np.r_[speech[0], speech[splits + 1]],
                                                 np.r_[speech[splits], speech[-1]])]
    shortest = int(min_phrase_s / HOP_S)
    merged = True
    while merged and len(runs) > 1:
        merged = False
        for i, (a, b) in enumerate(runs):
            if b - a < shortest:
                left = a - runs[i - 1][1] if i else None
                right = runs[i + 1][0] - b if i + 1 < len(runs) else None
                j = i - 1 if right is None or (left is not None and left <= right) else i + 1
                lo, hi = min(i, j), max(i, j)
                runs[lo:hi + 1] = [[runs[lo][0], runs[hi][1]]]
                merged = True
                break
    return [tuple(r) for r in runs]


def _chunks(a, b, size):
    """Split frames [a, b) into equal parts of about ``size`` frames."""
    n = max(1, int(round((b - a) / size)))
    edges = np.linspace(a, b, n + 1).round().astype(int)
    return list(zip(edges[:-1], edges[1:]))


@register
@dataclasses.dataclass
class PhraseLevel(Step):
    """Move speech toward ``target_db`` chunk by chunk, within ``gain_limit_db``.

    Each chunk's level is the energy mean of its frames over the speech floor
    (90th percentile - 30 dB), as loudness is heard: a mean of frame dB is
    pulled down by the gaps between words. Gains within ``deadband_db`` of
    zero are not applied. No gain raises a sample past ``peak_limit``.
    """

    name = "phrase_level"
    version = "phrase-leveling-v3"
    target_db: float = -27.0
    gain_limit_db: float = 6.0
    deadband_db: float = 1.0
    chunk_s: float = 1.5
    gap_s: float = .12
    min_phrase_s: float = .8
    noise_margin_db: float = 6.0
    peak_limit: float = .98

    def apply(self, samples, rate):
        import librosa

        hop = int(HOP_S * rate)
        db = 20 * np.log10(librosa.feature.rms(y=samples, frame_length=2 * hop, hop_length=hop)[0] + 1e-9)
        floor = float(np.percentile(db, 90) - 30)
        runs = phrases(db, floor, gap_s=self.gap_s, min_phrase_s=self.min_phrase_s,
                       noise_margin_db=self.noise_margin_db)
        if not runs:
            return samples, dict(status="unmeasurable", phrases=[])
        size = int(self.chunk_s / HOP_S)
        xs, ys, report = [], [], []
        for a, b in runs:
            chunks = []
            for c, d in _chunks(a, b, size):
                frames = db[c:d]
                voiced = frames[frames > floor]
                level = 10 * np.log10(np.mean(10 ** (voiced / 10))) if len(voiced) else self.target_db
                gain = self.target_db - float(level)
                gain = 0.0 if abs(gain) <= self.deadband_db else float(
                    np.clip(gain, -self.gain_limit_db, self.gain_limit_db))
                chunks.append(((c + d) / 2 * hop, gain))
            # Peaks are checked against the highest gain the phrase reaches.
            peak = float(np.max(np.abs(samples[a * hop:min(len(samples), b * hop)])) or 1e-9)
            ceiling = 20 * np.log10(self.peak_limit / peak)
            chunks = [(x, min(g, ceiling)) for x, g in chunks]
            xs += [a * hop] + [x for x, _ in chunks] + [b * hop]
            ys += [chunks[0][1]] + [g for _, g in chunks] + [chunks[-1][1]]
            report.append(dict(start=round(a * HOP_S, 2), end=round(b * HOP_S, 2),
                               gain_db=[round(g, 2) for _, g in chunks]))
        curve = np.interp(np.arange(len(samples)), xs, ys)
        levelled = (samples * 10 ** (curve / 20)).astype(np.float32)
        return levelled, dict(status="applied", target_db=self.target_db, phrases=report)
