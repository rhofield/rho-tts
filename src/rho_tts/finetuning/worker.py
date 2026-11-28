"""Single-utterance Breeze generation and validation inside the isolated worker."""

import math
import time
from pathlib import Path

import numpy as np

from ..reproducibility import _active_seed, _rng_lock, attempt_seed
from .planner import transcript_matches
from .storage import digest


def candidate(
    provider, text, instruction, cfg_scale, job_id, job_seed, output, validate=True, scoring_reference=None, attempt=0
):
    import soundfile as sf

    if instruction is None:
        from ..providers.breeze import NEUTRAL_INSTRUCTION

        instruction = NEUTRAL_INSTRUCTION
    if not instruction.strip() or not math.isfinite(cfg_scale) or cfg_scale <= 0:
        raise ValueError("Supply an instruction and positive finite CFG")
    seed = attempt_seed(job_seed, job_id, 0, 0, 0, attempt)
    path = Path(output)
    with _rng_lock:
        token = _active_seed.set(seed)
        old = provider.instruction, provider.cfg_scale
        try:
            provider.instruction, provider.cfg_scale = instruction, cfg_scale
            manifest = provider.generation_manifest(text, job_id=job_id, job_seed=job_seed)
            if manifest["segmentation"] != [[text]]:
                raise ValueError("The target must be exactly one unchanged spoken segment")
            started = time.monotonic()
            audio = provider._generate_audio(text).detach().cpu().numpy()
        finally:
            provider.instruction, provider.cfg_scale = old
            _active_seed.reset(token)
    if audio.ndim != 2 or audio.shape[0] != 1 or provider.sample_rate != 24000:
        raise ValueError("Expected mono 24 kHz Breeze output")
    sf.write(path, audio[0], provider.sample_rate, subtype="FLOAT")
    samples, rate = _read_wave(path)
    evidence = dict(
        text=text,
        selected_attempt_seed=seed,
        audio_sha256=digest(path),
        seconds=len(samples) / rate,
        manifest=manifest,
        encoding="WAV/FLOAT",
        inference_seconds=time.monotonic() - started,
    )
    evidence.update(_audio_checks(provider, path, text, samples, rate, validate, scoring_reference))
    return evidence


def _read_wave(path):
    import soundfile as sf

    samples, rate = sf.read(path, dtype="float32")
    if rate != 24000 or samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Expected finite 24 kHz mono speech")
    return samples, rate


def validate_audio(provider, path, text):
    samples, rate = _read_wave(path)
    return _audio_checks(provider, path, text, samples, rate, True)


def _audio_checks(provider, path, text, samples, rate, validate, scoring_reference=None):
    peak = np.max(np.abs(samples))
    evidence = {"audio_passed": bool(1e-5 <= peak < 1.0)}
    if validate:
        if peak < 1e-5:
            evidence.update(
                accent_passed=False,
                stt_passed=False,
                transcript="",
                similarity=0.0,
                speaker_judged=False,
            )
            return evidence
        import soundfile as sf

        from ..continuity import MIN_SPEAKER_SECONDS, _features, speech_seconds

        drift, accent = provider._validate_accent_drift(str(path))
        _, score, transcript = provider._validate_text_match(str(path), text)
        reference, reference_rate = sf.read(scoring_reference or provider._ref_audio_24k, dtype="float32")
        if reference.ndim == 2:
            reference = reference.mean(axis=1)
        original, _ = _features(reference, reference_rate)
        voice, _ = _features(samples, rate)
        evidence.update(
            accent_passed=bool(accent and drift is not None),
            accent_score=drift,
            stt_passed=transcript_matches(text, transcript),
            transcript=transcript,
            text_similarity=float(score),
            similarity=float(np.dot(original, voice)),
            speaker_judged=speech_seconds(samples, rate) >= MIN_SPEAKER_SECONDS,
        )
    return evidence
