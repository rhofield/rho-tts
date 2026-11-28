"""Reference-free voice quality of speech: UTMOS22 scores on short windows.

Codec TTS voices some stretches rough and hoarse (voiced frames lose their
harmonic structure), and every take tends to have a few. This does not pass
or fail a take; it ranks takes (:func:`take_score`, the mean of the worst
windows) and marks stretches worth listening to (:func:`listen_spans`).

UTMOS22-strong (VoiceMOS 2022 winner, via torch.hub ``tarepan/SpeechMOS``)
on 2 s windows was the best of the detectors tried against human labels of
Breeze narration: it put six of seven labelled artifacts in the worst 5-16%
of a video. Pitch tracking, cepstral peak prominence, harmonic-comb
strength, torchaudio SQUIM and Whisper word confidence all did worse. It
scores enhanced audio (e.g. :class:`~rho_tts.postprocess.enhance.ResembleEnhance`)
lower even where listeners preferred it, so compare like with like.

Needs torch, librosa and soundfile; the model downloads on first use.
"""

import threading
from pathlib import Path

import numpy as np

QUALITY_VERSION = 'utmos22-strong-v2'
HUB_REPO = 'tarepan/SpeechMOS:v1.2.0'
WINDOW_S = 2.0
STEP_S = .5
RATE = 16000
# A window is scored only if at least this share of its 20 ms frames is
# speech (within ``SPEECH_RANGE_DB`` of the loud end of the file). UTMOS reads
# a window that is mostly pause as bad speech: a gap between sections scored
# 1.9 and a long pause 1.4, far under any real artifact.
MIN_SPEECH_SHARE = .5
SPEECH_RANGE_DB = 25.0
# A take's score: the mean of its worst windows, since one rough stretch is
# what is heard, not the average.
WORST_FRACTION = .2
# Windows at or under this score are marked for listening. On a 5-minute
# Breeze narration (mostly-pause windows excluded) 3.89 was the 20th
# percentile and caught 6 of
# 7 human-labelled artifacts, which all sat in the worst 16% but one (4.38).
# Set it for recall: a missed artifact costs more than an extra listen.
LISTEN_BELOW = 3.89

_model = None
_lock = threading.Lock()


def _load():
    global _model
    with _lock:
        if _model is None:
            import torch
            _model = torch.hub.load(HUB_REPO, 'utmos22_strong', trust_repo=True).eval()
    return _model


def window_scores(samples, rate):
    """[(start seconds, UTMOS)] for each 2 s window of mono ``samples`` holding sound."""
    import librosa
    import torch
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if rate != RATE:
        samples = librosa.resample(samples, orig_sr=rate, target_sr=RATE)
    width, step, hop = int(WINDOW_S * RATE), int(STEP_S * RATE), int(.02 * RATE)
    if len(samples) < hop * 2:
        return []
    db = 20 * np.log10(librosa.feature.rms(y=samples, frame_length=2 * hop, hop_length=hop)[0] + 1e-9)
    speech = db > np.percentile(db, 90) - SPEECH_RANGE_DB
    starts = range(0, max(1, len(samples) - width + 1), step)
    windows = [(start, samples[start:start + width]) for start in starts
               if speech[start // hop:(start + width) // hop].mean() >= MIN_SPEECH_SHARE]
    if not windows:
        return []
    model = _load()
    scores = []
    with torch.inference_mode():
        for start, window in windows:
            scores.append((round(start / RATE, 2), round(float(model(torch.from_numpy(window)[None], RATE)), 3)))
    return scores


def take_score(scores):
    """Mean of the worst ``WORST_FRACTION`` of windows; higher is cleaner. None without windows."""
    if not scores:
        return None
    values = np.sort([s for _, s in scores])
    return round(float(np.mean(values[:max(1, int(np.ceil(len(values) * WORST_FRACTION)))])), 3)


def score_file(path):
    """``dict(version, score, windows)`` for an audio file, cached beside it."""
    import json

    import soundfile as sf
    path = Path(path)
    cache = path.with_name(path.name + '.quality.json')
    if cache.is_file():
        data = json.loads(cache.read_text())
        if data.get('version') == QUALITY_VERSION:
            return data
    samples, rate = sf.read(path, dtype='float32')
    windows = window_scores(samples, rate)
    data = dict(version=QUALITY_VERSION, score=take_score(windows), windows=windows)
    cache.write_text(json.dumps(data))
    return data


def listen_spans(scores, threshold=LISTEN_BELOW):
    """Merged [start, end, worst score] stretches whose windows score at or under ``threshold``."""
    spans = []
    for start, score in scores:
        if score > threshold:
            continue
        end = start + WINDOW_S
        if spans and start <= spans[-1][1]:
            spans[-1] = [spans[-1][0], end, min(spans[-1][2], score)]
        else:
            spans.append([start, end, score])
    return [(round(a, 2), round(b, 2), round(s, 2)) for a, b, s in spans]
