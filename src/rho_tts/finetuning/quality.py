"""Detect repeated takes after small gain, padding or encoding changes."""

import numpy as np


def waveform_signature(path):
    import soundfile as sf

    samples, rate = sf.read(path, dtype="float32")
    if rate != 24000 or samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Expected finite 24 kHz mono speech")
    peak = float(np.max(np.abs(samples)))
    if not 0 < peak < 1:
        raise ValueError("Silent or clipped waveform")
    active = np.flatnonzero(np.abs(samples) > peak * 0.01)
    take = samples[active[0] : active[-1] + 1]
    # A fixed subsample of waveform polarity/amplitude distinguishes performances
    # of the same sentence while ignoring gain and surrounding digital silence.
    signature = take[np.linspace(0, len(take) - 1, 1024, dtype=int)]
    norm = np.linalg.norm(signature)
    if not norm:
        raise ValueError("No usable acoustic signature")
    return len(take), signature / norm


def repeated_take(signature, previous):
    length, vector = signature
    return any(
        abs(length - other_length) <= max(1, length * 0.005) and abs(float(vector @ other)) > 0.995
        for other_length, other in previous
    )
