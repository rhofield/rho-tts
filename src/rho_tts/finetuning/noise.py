"""Reduce steady noise in pauses while leaving nearby speech alone."""

from io import BytesIO

import numpy as np
import soundfile as sf

NOISE_GAIN_DB = -6.0


def quiet_noise_cleanup(path):
    """Return cleaned WAV bytes and evidence, or no replacement when there is no safe pause."""
    samples, rate = sf.read(path, dtype="float32")
    if rate != 24000 or samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Expected finite 24 kHz mono speech")
    frame = rate // 50
    frames = samples[: len(samples) // frame * frame].reshape(-1, frame)
    if len(frames) < 25:
        return None, {"status": "no_safe_pause"}
    db = 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-9)
    quiet = db <= min(-42.0, np.percentile(db, 75) - 20)
    boundaries = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    envelope = np.ones_like(samples)
    # Leave 100 ms around transitions plus 60 ms smooth ramps inside each pause.
    guard = 5
    ramp_frames = 3
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp_frames * frame))
    amount = 1 - 10 ** (NOISE_GAIN_DB / 20)
    intervals = []
    for start, end in zip(boundaries[::2], boundaries[1::2]):
        if end - start < 2 * (guard + ramp_frames) + 3:
            continue
        interior = db[start + guard : end - guard]
        floor, ceiling = np.percentile(interior, (20, 80))
        if floor < -80 or ceiling - floor > 6:
            continue
        a, b = (start + guard) * frame, (end - guard) * frame
        envelope[a : a + len(ramp)] -= amount * ramp
        envelope[a + len(ramp) : b - len(ramp)] -= amount
        envelope[b - len(ramp) : b] -= amount * ramp[::-1]
        intervals.append([a / rate, b / rate])
    if not intervals:
        return None, {"status": "no_safe_pause"}
    wav = BytesIO()
    sf.write(wav, samples * envelope, rate, format="WAV", subtype="FLOAT")
    return wav.getvalue(), {"status": "applied", "gain_db": NOISE_GAIN_DB, "intervals_s": intervals}
