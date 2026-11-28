"""Shorten over-long pauses between words: generated speech sometimes stalls mid-sentence."""

from __future__ import annotations

import dataclasses

import numpy as np

from ._levels import speech_threshold_db
from .base import Step, register

# A frame is quiet this far under the estimated speech level.
QUIET_DB = 30.0


def quiet_frames(samples, rate, window_s=.03):
    """``(mask, frame length)``: per-frame mask of frames ``QUIET_DB`` under the speech level."""
    window = int(window_s * rate)
    frames = len(samples) // window
    if not frames:
        return np.zeros(0, dtype=bool), window
    power = 10 * np.log10(np.mean(samples[:frames * window].reshape(frames, window) ** 2, axis=1) + 1e-12)
    return power < speech_threshold_db(power, QUIET_DB), window


def quiet_runs(samples, rate, window_s=.03):
    """(first, last) sample indices of each quiet run between the first and last speech."""
    quiet, window = quiet_frames(samples, rate, window_s)
    loud = np.flatnonzero(~quiet)
    runs, start = [], None
    for index in range(loud[0], loud[-1] + 1) if len(loud) else []:
        if quiet[index] and start is None:
            start = index
        elif not quiet[index] and start is not None:
            runs.append((start * window, index * window))
            start = None
    return runs


def shorten_pauses(samples, rate, *, max_pause_s=2.0, keep_pause_s=.7, crossfade_s=.02, window_s=.03):
    """``(samples, changes)``: each pause over ``max_pause_s`` cut to ``keep_pause_s``.

    A pause keeps its first and last halves of the kept length, crossfaded, so
    the breath into and out of it stays. Leading and trailing silence is not a
    pause and is left alone.
    """
    changes, pieces, position = [], [], 0
    fade = int(crossfade_s * rate)
    for first, last in quiet_runs(samples, rate, window_s):
        seconds = (last - first) / rate
        keep = seconds if seconds <= max_pause_s else keep_pause_s
        half = int(keep * rate / 2)
        if keep >= seconds or last - first <= 2 * half + 2 * fade:
            continue
        head_end, tail_start = first + half, last - half
        ramp = np.linspace(1, 0, fade)
        joint = samples[head_end:head_end + fade] * ramp + samples[tail_start - fade:tail_start] * ramp[::-1]
        pieces += [samples[position:head_end], joint]
        position = tail_start
        changes.append(dict(at=round(first / rate, 2), before=round(seconds, 2), after=round(keep, 2)))
    pieces.append(samples[position:])
    return np.concatenate(pieces), changes


@register
@dataclasses.dataclass
class TrimPauses(Step):
    """Shorten pauses over ``max_pause_s`` to ``keep_pause_s``, repeating until nothing changes.

    Shortening one pause shifts the speech level the quiet floor is set from,
    which can join two runs either side of a blip, so it runs up to ``passes`` times.
    """

    name = "trim_pauses"
    version = "trim-pauses-v2"
    max_pause_s: float = 2.0
    keep_pause_s: float = .7
    crossfade_s: float = .02
    window_s: float = .03
    passes: int = 3

    def apply(self, samples, rate):
        shortened = []
        for _ in range(self.passes):
            samples, changes = shorten_pauses(samples, rate, max_pause_s=self.max_pause_s,
                                              keep_pause_s=self.keep_pause_s, crossfade_s=self.crossfade_s,
                                              window_s=self.window_s)
            shortened += changes
            if not changes:
                break
        return np.asarray(samples, dtype=np.float32), dict(shortened=shortened)
