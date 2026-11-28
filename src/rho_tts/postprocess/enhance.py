"""Speech enhancers run as external programs: DeepFilterNet and Resemble Enhance.

Both keep the input's sample rate and length (to within one model frame,
restored from the input), so timings measured before enhancement, such as
word alignments, still hold after it.
"""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
from os.path import expanduser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .base import Step, local, register

# Tolerated length change before the result is rejected, in seconds.
MAX_LENGTH_CHANGE_S = .05


def _fit(original, processed, rate, what):
    """``processed`` trimmed or padded from ``original`` to its length; raises on a real length change."""
    if abs(len(processed) - len(original)) > rate * MAX_LENGTH_CHANGE_S:
        raise ValueError(f"{what} changed the audio duration unexpectedly")
    processed = processed[:len(original)]
    if len(processed) < len(original):
        # Delay compensation can drop the final model frame. Restore that
        # tail from the input, blending the last 5 ms at the join.
        blend = min(rate // 200, len(processed))
        if blend:
            mix = np.linspace(0, 1, blend, dtype=np.float32)
            processed = processed.copy()
            processed[-blend:] = processed[-blend:] * (1 - mix) + original[len(processed) - blend:len(processed)] * mix
        processed = np.concatenate((processed, original[len(processed):]))
    if not np.isfinite(processed).all():
        raise ValueError(f"{what} returned invalid audio")
    return processed.astype(np.float32)


def _run(args, what, timeout):
    result = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{what} failed: {result.stderr[-1500:]}")


def _find_executable(command, what):
    command = expanduser(command)
    executable = shutil.which(command)
    if executable is None:
        raise FileNotFoundError(f"{what} is missing or not executable: {command}")
    return Path(executable).absolute()


@register
@dataclasses.dataclass
class DeepFilter(Step):
    """DeepFilterNet noise suppression via its ``deep-filter`` binary, at 48 kHz, limited to ``attenuation_db``.

    Needs ``ffmpeg`` on PATH for the 48 kHz round trip.
    """

    name = "deepfilter"
    version = "deepfilter-v1"
    executable: str = local(default="deep-filter")
    attenuation_db: float = 10.0

    def apply(self, samples, rate):
        import soundfile as sf

        binary = _find_executable(self.executable, "DeepFilterNet executable")
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source, upsampled, out_dir = tmp / "source.wav", tmp / "narration.wav", tmp / "enhanced"
            out_dir.mkdir()
            sf.write(source, samples, rate, subtype="FLOAT")
            _run(["ffmpeg", "-y", "-v", "error", "-i", source, "-ar", "48000", "-c:a", "pcm_s16le", upsampled],
                 "ffmpeg", 300)
            _run([binary, "-D", "-a", self.attenuation_db, "-o", out_dir, upsampled], "DeepFilterNet", 300)
            restored = tmp / "restored.wav"
            _run(["ffmpeg", "-y", "-v", "error", "-i", out_dir / upsampled.name, "-ar", rate, "-c:a", "pcm_f32le",
                  restored], "ffmpeg", 300)
            clean, clean_rate = sf.read(restored, dtype="float32")
        if clean_rate != rate:
            raise ValueError("DeepFilterNet changed the sample rate unexpectedly")
        clean = _fit(samples, clean, rate, "DeepFilterNet")
        if np.max(np.abs(clean), initial=0) > 1.0:
            raise ValueError("DeepFilterNet returned clipped audio")
        return clean, dict(attenuation_db=self.attenuation_db)


@register
@dataclasses.dataclass
class ResembleEnhance(Step):
    """Resemble Enhance (denoiser + flow-matching enhancer), run by ``python`` with weights in ``run_dir``.

    It rebuilds harmonic structure that codec TTS sometimes smears into a
    rough, hoarse voice; by ear it beat DeepFilterNet on Breeze narration,
    although UTMOS scored its output lower, so don't judge it by UTMOS.
    ``lambd`` is the denoising strength (0-1).

    Resemble Enhance pins torch 2.1 and deepspeed, so it runs under its own
    interpreter. Inference needs neither the pinned torch nor real deepspeed:
    a venv with ``resemble-enhance`` installed ``--no-deps``, a stub
    ``deepspeed`` package and the caller's torch on its path works. Weights:
    ``huggingface_hub.snapshot_download('ResembleAI/resemble-enhance',
    allow_patterns=['enhancer_stage2/*'])``.
    """

    name = "resemble_enhance"
    version = "resemble-enhance-v1"
    python: str = local(default="python")
    run_dir: str = local(default="")
    lambd: float = .5
    nfe: int = 64
    tau: float = .5
    solver: str = "midpoint"
    peak_limit: float = .98
    timeout_s: float = local(default=1800.0)

    def apply(self, samples, rate):
        import soundfile as sf

        python = _find_executable(self.python, "Resemble Enhance Python")
        weights = Path(self.run_dir).expanduser()
        if not weights.exists():
            raise FileNotFoundError(f"Resemble Enhance weights are missing: {weights}")
        worker = Path(__file__).with_name("resemble_worker.py")
        with TemporaryDirectory() as tmp:
            source, enhanced_path = Path(tmp) / "source.wav", Path(tmp) / "enhanced.wav"
            sf.write(source, samples, rate, subtype="FLOAT")
            # -I: the worker must import only the enhancer venv's packages.
            _run([python, "-I", worker, source, enhanced_path, weights, self.lambd, self.nfe, self.tau, self.solver],
                 "Resemble Enhance", self.timeout_s)
            enhanced, enhanced_rate = sf.read(enhanced_path, dtype="float32")
        if enhanced.ndim > 1:
            enhanced = enhanced.mean(axis=1)
        if enhanced_rate != rate:
            import librosa
            enhanced = librosa.resample(enhanced, orig_sr=enhanced_rate, target_sr=rate)
        enhanced = _fit(samples, enhanced, rate, "Resemble Enhance")
        peak = float(np.max(np.abs(enhanced), initial=0))
        scale = self.peak_limit / peak if peak > self.peak_limit else 1.0
        return (enhanced * scale).astype(np.float32), dict(lambd=self.lambd, peak_scaled=round(scale, 4))
