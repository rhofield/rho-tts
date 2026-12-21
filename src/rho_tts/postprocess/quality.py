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

import json
import threading
from os import fstat
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ._levels import centered_frame_db, speech_threshold_db

QUALITY_VERSION = 'utmos22-strong-v3'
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
_lock = threading.RLock()


def _load():
    global _model
    with _lock:
        if _model is None:
            import torch
            _model = torch.hub.load(HUB_REPO, 'utmos22_strong', trust_repo=True).eval()
    return _model


def window_scores(samples, rate, *, device="cpu", batch_size=1, cancel=None, verify_threshold=None):
    """[(start seconds, UTMOS)] for each 2 s window of mono ``samples`` holding sound."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if rate != RATE:
        import librosa

        samples = librosa.resample(samples, orig_sr=rate, target_sr=RATE)
    width, step, hop = int(WINDOW_S * RATE), int(STEP_S * RATE), int(.02 * RATE)
    if len(samples) < hop * 2:
        return []
    db = centered_frame_db(samples, hop)
    speech = db >= speech_threshold_db(db, SPEECH_RANGE_DB)
    last_start = max(0, len(samples) - width)
    starts = list(range(0, last_start + 1, step))
    if starts[-1] != last_start:
        starts.append(last_start)

    speech_starts = []
    for start in starts:
        end = min(start + width, len(samples))
        first_frame = (start + hop - 1) // hop
        end_frame = (end + hop - 1) // hop
        if speech[first_frame:end_frame].mean() >= MIN_SPEECH_SHARE:
            speech_starts.append(start)
    if not speech_starts:
        return []

    import torch

    if not 1 <= batch_size <= 64:
        raise ValueError("batch_size must be between 1 and 64")
    scores = []
    # The cached model is shared with CPU take ranking. Never move it while
    # another call is scoring, or hold GPU memory after a finished track.
    with _lock, torch.inference_mode():
        model = _load()
        try:
            if device != "cpu":
                model.to(device)
            for index in range(0, len(speech_starts), batch_size):
                if cancel:
                    cancel()
                group = speech_starts[index:index + batch_size]
                windows = np.stack([samples[start:start + width] for start in group])
                result = model(torch.from_numpy(windows).to(device), RATE)
                values = torch.as_tensor(result).reshape(-1).cpu().tolist()
                if len(values) != len(group):
                    raise ValueError("Expected one UTMOS score per window")
                scores.extend((start / RATE, round(value, 3)) for start, value in zip(group, values))
        finally:
            if device != "cpu":
                model.cpu()
        # Batched CUDA can shift rounded scores by 0.001. Recheck only
        # borderline listening decisions using the calibrated CPU path.
        if device != "cpu" and verify_threshold is not None:
            for index, (start, value) in enumerate(scores):
                if abs(value - verify_threshold) <= .0021:
                    if cancel:
                        cancel()
                    offset = speech_starts[index]
                    window = torch.from_numpy(samples[offset:offset + width][None, :])
                    original = torch.as_tensor(model(window, RATE)).item()
                    scores[index] = (start, round(original, 3))
    return scores


def take_score(scores):
    """Mean of the worst ``WORST_FRACTION`` of windows; higher is cleaner. None without windows."""
    if not scores:
        return None
    values = np.sort([s for _, s in scores])
    return round(float(np.mean(values[:max(1, int(np.ceil(len(values) * WORST_FRACTION)))])), 3)


def _file_stamp(source):
    stat = fstat(source.fileno())
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def score_file(path):
    """``dict(version, score, windows)`` for an audio file, cached beside it."""
    import soundfile as sf

    path = Path(path)
    cache = path.with_name(path.name + '.quality.json')
    # Identify the same file that soundfile decodes, even if the path is replaced.
    with path.open("rb") as source:
        stamp = _file_stamp(source)
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
        except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
            cached = None
        if isinstance(cached, dict) and cached.get("version") == QUALITY_VERSION and cached.get("source") == stamp:
            return dict(version=QUALITY_VERSION, score=cached["score"], windows=[tuple(w) for w in cached["windows"]])

        samples, rate = sf.read(source, dtype="float32")
        windows = window_scores(samples, rate)
        data = dict(version=QUALITY_VERSION, score=take_score(windows), windows=windows)
        if _file_stamp(source) == stamp:
            with TemporaryDirectory(dir=cache.parent) as staging_dir:
                staged = Path(staging_dir) / "quality.json"
                staged.write_text(json.dumps(dict(data, source=stamp)), encoding="utf-8")
                staged.replace(cache)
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
