"""Level the edges of a reviewed clip with a bounded gain ramp."""

from io import BytesIO

import numpy as np
import soundfile as sf

EDGE_SECONDS = 1.5
EDGE_LIMIT_DB = 5.0
GAIN_LIMIT_DB = 6.0
TARGET_DB = 4.8
PEAK_LIMIT = 0.98


def edge_levels(samples, rate):
    # Measure 40 ms RMS frames every 20 ms, using the video's speech floor.
    hop = int(0.02 * rate)
    padded = np.pad(samples.astype(np.float64), hop)
    energy = np.r_[0.0, np.cumsum(padded**2)]
    frames = np.arange(0, len(samples) + 1, hop)
    db = 20 * np.log10(np.sqrt(np.maximum(0, energy[frames + 2 * hop] - energy[frames]) / (2 * hop)) + 1e-9)
    floor = np.percentile(db, 90) - 30
    speech = np.flatnonzero(db > floor)
    edge = int(EDGE_SECONDS * rate / hop)
    if not len(speech) or speech[-1] - speech[0] < 3 * edge:
        return None
    first, last = speech[0], speech[-1] + 1
    regions = (db[first : first + edge], db[first + edge : last - edge], db[last - edge : last])
    voiced = [region[region > floor] for region in regions]
    if not all(region.size for region in voiced):
        return None
    head, middle, tail = map(np.mean, voiced)
    return int(first * hop), int(last * hop), np.array([head - middle, tail - middle]).round(2), float(middle)


def leveled_audio(path, *, previous_tail_db=None, next_head_db=None, seam_limit_db=6.0):
    """Return replacement WAV bytes if a repair passes, plus its measurement record."""
    samples, rate = sf.read(path, dtype="float32")
    if rate != 24000 or samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Expected finite 24 kHz mono speech")
    measured = edge_levels(samples, rate)
    if measured is None:
        return None, {"status": "unmeasurable"}
    first, last, before, middle = measured
    report = {"before_db": before.tolist()}

    def passes(levels, middle_db):
        return (
            np.max(np.abs(levels)) <= EDGE_LIMIT_DB
            and (previous_tail_db is None or levels[0] + middle_db - previous_tail_db <= seam_limit_db)
            and (next_head_db is None or next_head_db - levels[1] - middle_db <= seam_limit_db)
        )

    if passes(before, middle):
        return None, dict(report, status="within_limit")

    index = np.arange(len(samples))
    edge = int(EDGE_SECONDS * rate)
    blend = min(edge, (last - first - 2 * edge) / 2)
    ramps = np.clip(np.array([(first + edge + blend - index) / blend, (index - last + edge + blend) / blend]), 0, 1)
    ramps = ramps**2 * (3 - 2 * ramps)
    # Cap each positive ramp by its peak headroom without flattening individual samples.
    headroom = 20 * np.log10(PEAK_LIMIT / np.maximum(np.abs(samples), 1e-9))
    positive_limits = [
        min(GAIN_LIMIT_DB, max(0.0, float(np.min(headroom[ramp > 0] / ramp[ramp > 0])))) for ramp in ramps
    ]
    gain = np.zeros(2)
    current = before
    for _ in range(4):
        target = np.clip(current, -TARGET_DB, TARGET_DB)
        if previous_tail_db is not None:
            target[0] = min(target[0], previous_tail_db + seam_limit_db - 0.2 - middle)
        if next_head_db is not None:
            target[1] = max(target[1], next_head_db - seam_limit_db + 0.2 - middle)
        change = target - current
        gain = np.clip(gain + change, -GAIN_LIMIT_DB, positive_limits)
        adjusted = (samples * 10 ** ((gain @ ramps) / 20)).astype(np.float32)
        measured = edge_levels(adjusted, rate)
        if measured is None:
            break
        current, middle = measured[2:]
        if passes(current, middle):
            wav = BytesIO()
            sf.write(wav, adjusted, rate, format="WAV", subtype="FLOAT")
            report.update(status="applied", after_db=current.tolist(), gain_db=gain.round(2).tolist())
            return wav.getvalue(), report
    return None, dict(report, status="outside_limit")
