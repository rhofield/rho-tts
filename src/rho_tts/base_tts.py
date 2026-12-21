"""
Abstract base class for TTS implementations.

Provides shared functionality for audio processing, validation, and text handling
that can be reused across different TTS providers.
"""
import asyncio
import logging
import json
import hashlib
import math
import os
import random
import shutil
import tempfile
import traceback
from time import perf_counter
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
import torch
import torchaudio

from .cancellation import CancellationToken, CancelledException
from .continuity import ContinuityConfig, ContinuityValidator
from .exceptions import AudioGenerationError, FormatConversionError, ValidationError
from .provider_info import ProviderInfo
from .result import GenerationResult
from .reproducibility import (_active_seed, _active_job, attempt_seed, scoped_generation, generation_manifest, fingerprint)

logger = logging.getLogger(__name__)

# Supported output formats
_SUPPORTED_FORMATS = {"wav", "mp3", "flac", "ogg"}

# Default phonetic mapping - users can override via constructor
DEFAULT_PHONETIC_MAPPING: Dict[str, str] = {}


def _timed(timings, name, call, *args):
    start = perf_counter()
    try:
        return call(*args)
    finally:
        timings[name] = round(perf_counter() - start, 6)


class BaseTTS(ABC):
    """Abstract base class for TTS implementations."""

    strict_validation = False
    # Active-speech level (dBFS) each generated segment is scaled to before
    # validation and joining; None leaves segment loudness as generated.
    segment_level_db: Optional[float] = None

    MAX_MODEL_CHARS = 3000
    BYTES_PER_CHAR_ESTIMATE = 500_000

    def __init__(
        self,
        device: str = "cuda",
        seed: int = 789,
        deterministic: bool = False,
        phonetic_mapping: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize base TTS configuration.

        Args:
            device: Device to run the model on ('cuda' or 'cpu')
            seed: Random seed for consistent voice generation
            deterministic: If True, use deterministic CUDA operations (slower but reproducible)
            phonetic_mapping: Custom word-to-pronunciation mapping for improving TTS output.
                            Example: {"exocrine": "exo-crene"}
        """
        self.device = device
        self.seed = seed
        self.deterministic = deterministic
        self.phonetic_mapping = phonetic_mapping if phonetic_mapping is not None else DEFAULT_PHONETIC_MAPPING.copy()
        self._set_seeds()

        # Generation parameters (subclasses override as needed)
        self.max_chars_per_segment = 800
        self.max_iterations = 1

        # Validation thresholds (subclasses override as needed)
        self.accent_drift_threshold = 0.17
        self.text_similarity_threshold = 0.85
        self.sound_decay_threshold = 0.3
        self.max_decay_retries = 3

        # Audio segment smoothing parameters
        self.silence_threshold_db = -50.0
        self.crossfade_duration_sec = 0.05
        self.trim_silence = True
        self.fade_duration_sec = 0.02
        self.force_sentence_split = True
        # Delimiter text is split on before length limits apply; None sends each text whole.
        self.split_on: Optional[str] = ". "
        # Sentences shorter than this merge with a neighbour; 0 keeps every split.
        self.min_segment_chars = 0
        self.inter_sentence_pause_sec = 0.1

        # Voice ID for per-voice classifier model lookup (set by UI state)
        self.voice_id: Optional[str] = None

        # Custom drift classifier model path (overrides voice_id lookup)
        self.drift_model_path: Optional[str] = None

        # Auto-sort: copy attempts to good/bad training folders after drift detection
        self.auto_sort_good_threshold: Optional[float] = None
        self.auto_sort_bad_threshold: Optional[float] = None
        self.auto_sort_good_dir: Optional[str] = None
        self.auto_sort_bad_dir: Optional[str] = None

        # Smart segmentation state
        self._max_chars_explicit = False
        self._max_model_chars = self.MAX_MODEL_CHARS

        # Voice encoder for speaker similarity validation (lazy loaded)
        self._voice_encoder = None
        self.reference_embedding = None

    # -- Context manager protocol ----------------------------------------------

    def close(self) -> None:
        """Release resources (model, GPU memory). Override in subclasses."""
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    # -- Provider introspection ------------------------------------------------

    @classmethod
    def provider_info(cls) -> ProviderInfo:
        """Return metadata about this provider.

        Override in subclasses to provide accurate capabilities.
        """
        return ProviderInfo(name=cls.__name__)

    # -- Lazy-loaded helpers ---------------------------------------------------

    @property
    def voice_encoder(self):
        """Lazy-load voice encoder to avoid import cost when not needed."""
        if self._voice_encoder is None:
            try:
                from resemblyzer import VoiceEncoder
                self._voice_encoder = VoiceEncoder()
            except ImportError:
                raise ImportError(
                    "resemblyzer is required for speaker similarity validation. "
                    "Install it with: pip install rho-tts[validation]"
                )
        return self._voice_encoder

    def _set_seeds(self):
        """Set random seeds for reproducible generation."""
        seed = _active_seed.get()
        seed = self.seed if seed is None else seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        if self.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True

    def _get_available_memory_bytes(self) -> int:
        """Get available memory: VRAM on GPU, system RAM on CPU."""
        if self.device == "cuda" and torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info()
            return free
        try:
            import psutil
            return psutil.virtual_memory().available
        except ImportError:
            try:
                mem_bytes = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_AVPHYS_PAGES')
                return mem_bytes
            except (ValueError, OSError):
                return 8 * 1024**3  # conservative 8GB default

    def _compute_max_chars(self) -> int:
        """Compute max chars based on model limit and 80% of available resources."""
        if self._max_chars_explicit:
            return self.max_chars_per_segment

        model_max = self._max_model_chars
        bytes_per_char = self.BYTES_PER_CHAR_ESTIMATE

        available = self._get_available_memory_bytes()
        resource_max = int(available / bytes_per_char) if bytes_per_char > 0 else model_max

        effective = int(min(model_max, resource_max) * 0.8)
        return max(effective, 200)

    def _apply_phonetic_mapping(self, text: str) -> str:
        """
        Apply phonetic mappings to improve TTS pronunciation.

        Args:
            text: Original text

        Returns:
            Text with phonetic mappings applied
        """
        updated_text = text
        for original, phonetic in self.phonetic_mapping.items():
            updated_text = updated_text.replace(original, phonetic)
        return updated_text

    def _validate_accent_drift(self, audio_path: str) -> tuple:
        """Run accent drift validation if classifier is available."""
        if not getattr(self, 'voice_cloning', False):
            return None, True
        try:
            from .validation.classifier import predict_accent_drift_probability
            drift_prob = predict_accent_drift_probability(
                audio_path, voice_id=self.voice_id, model_path=self.drift_model_path,
            )
            if self.strict_validation and (
                drift_prob is None or not math.isfinite(drift_prob) or not 0 <= drift_prob <= 1
            ):
                raise ValidationError(
                    "Accent drift validation unavailable: check the voice classifier model "
                    "and install rho-tts[validation] in the provider environment."
                )
            if drift_prob is None or not math.isfinite(drift_prob) or not 0 <= drift_prob <= 1:
                logger.warning("Accent drift analysis failed (feature extraction error), skipping validation")
                return None, True
            # Classifiers return NumPy scalars; the verdict crosses the isolation
            # boundary as JSON, which rejects numpy.bool.
            drift_prob = float(drift_prob)
            passed = bool(drift_prob < self.accent_drift_threshold)
            logger.info(f"Accent drift likelihood: {drift_prob:.2f} (threshold: {self.accent_drift_threshold:.2f})")
            return drift_prob, passed
        except ImportError:
            if self.strict_validation:
                raise ValidationError("Accent drift validation unavailable: install rho-tts[validation].")
            logger.debug("Accent drift classifier not available, skipping validation")
            return None, True

    def _auto_sort_audio(self, temp_path: str, drift_prob: float) -> None:
        """Copy audio to good/ or bad/ training folder based on drift score."""
        good_dir = getattr(self, 'auto_sort_good_dir', None)
        bad_dir = getattr(self, 'auto_sort_bad_dir', None)
        good_thresh = getattr(self, 'auto_sort_good_threshold', None)
        bad_thresh = getattr(self, 'auto_sort_bad_threshold', None)
        if good_dir is None and bad_dir is None:
            return
        try:
            if good_dir and good_thresh is not None:
                if drift_prob < good_thresh:
                    os.makedirs(good_dir, exist_ok=True)
                    dest = os.path.join(good_dir, os.path.basename(temp_path))
                    shutil.copy2(temp_path, dest)
                    logger.info(f"      Auto-sorted to good: {dest}")
                    return
            if bad_dir and bad_thresh is not None:
                if drift_prob > bad_thresh:
                    os.makedirs(bad_dir, exist_ok=True)
                    dest = os.path.join(bad_dir, os.path.basename(temp_path))
                    shutil.copy2(temp_path, dest)
                    logger.info(f"      Auto-sorted to bad: {dest}")
                    return
            # Middle zone: skip
        except OSError as e:
            logger.warning(f"      Auto-sort failed (non-fatal): {e}")

    def _validate_text_match(self, audio_path: str, expected_text: str) -> tuple:
        """Run STT text matching validation if available."""
        try:
            from .validation.stt.stt_validator import validate_audio_text_match
            is_accurate, similarity, transcribed = validate_audio_text_match(
                audio_path, expected_text, self.text_similarity_threshold
            )
            if self.strict_validation and transcribed is None:
                raise ValidationError("Transcription validation unavailable: check the speech recognizer logs.")
            return is_accurate, similarity, transcribed
        except ImportError:
            if self.strict_validation:
                raise ValidationError("Transcription validation unavailable: install rho-tts[validation].")
            logger.debug("STT validator not available, skipping text validation")
            return True, 1.0, None

    def _log_text_diff(self, expected: str, transcribed: str) -> None:
        """Log word-level differences between expected and transcribed text."""
        from difflib import SequenceMatcher

        exp_words = expected.lower().split()
        trans_words = transcribed.lower().split()
        sm = SequenceMatcher(None, exp_words, trans_words)

        missing = []  # in expected but not transcribed
        added = []    # in transcribed but not expected
        changed = []  # substitutions

        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "delete":
                missing.extend(exp_words[i1:i2])
            elif op == "insert":
                added.extend(trans_words[j1:j2])
            elif op == "replace":
                changed.append(
                    f"'{' '.join(exp_words[i1:i2])}' -> '{' '.join(trans_words[j1:j2])}'"
                )

        parts = []
        if missing:
            parts.append(f"missing: {' '.join(missing)}")
        if added:
            parts.append(f"extra: {' '.join(added)}")
        if changed:
            parts.append(f"changed: {', '.join(changed)}")

        if parts:
            logger.warning(f"      Text diff: {'; '.join(parts)}")
        else:
            logger.warning(f"      Text diff: difference is in punctuation/formatting only")
            logger.warning(f"      Expected: {expected[:80]}")
            logger.warning(f"      Got:      {transcribed[:80]}")

    def _validate_sound_decay(self, audio: torch.Tensor) -> tuple:
        """Check if audio volume decays significantly over its duration.

        Compares the RMS energy of the first and last thirds of the audio.
        Returns (ratio, is_ok) where ratio is last_rms / first_rms.
        A ratio below sound_decay_threshold means the audio has decayed too much.
        """
        if audio.numel() == 0:
            return 1.0, True

        flat = audio.flatten()
        n = flat.shape[0]
        third = n // 3

        if third < 1:
            return 1.0, True

        first_rms = torch.sqrt(torch.mean(flat[:third] ** 2)).item()
        last_rms = torch.sqrt(torch.mean(flat[-third:] ** 2)).item()

        if first_rms < 1e-8:
            return 1.0, True

        ratio = last_rms / first_rms
        threshold = getattr(self, 'sound_decay_threshold', 0.3)
        is_ok = ratio >= threshold
        return ratio, is_ok

    def _compute_speaker_similarity(self, wav_tensor: torch.Tensor) -> float:
        """
        Compute cosine similarity between generated audio and reference voice.

        Args:
            wav_tensor: Generated audio tensor

        Returns:
            Cosine similarity score (0-1, higher is more similar)
        """
        from resemblyzer import preprocess_wav

        wav_np = wav_tensor.cpu().numpy().flatten()
        preprocessed_wav = preprocess_wav(wav_np, source_sr=self.sample_rate)
        generated_embedding = self.voice_encoder.embed_utterance(preprocessed_wav)

        dot_product = np.dot(self.reference_embedding, generated_embedding)
        norm_reference = np.linalg.norm(self.reference_embedding)
        norm_generated = np.linalg.norm(generated_embedding)
        similarity = dot_product / (norm_reference * norm_generated)

        return similarity

    def _trim_silence(self, audio: torch.Tensor, from_start: bool = True, from_end: bool = True) -> torch.Tensor:
        """
        Trim silence from the beginning and/or end of an audio tensor.

        Args:
            audio: Audio tensor of shape (channels, samples) or (samples,)
            from_start: Whether to trim silence from the beginning
            from_end: Whether to trim silence from the end

        Returns:
            Trimmed audio tensor
        """
        if not self.trim_silence or audio.numel() == 0:
            return audio

        if audio.dim() == 1:
            audio = audio.unsqueeze(0)

        window_size = int(self.sample_rate * 0.01)
        threshold = 10 ** (self.silence_threshold_db / 20)

        audio_squared = audio ** 2
        energy = torch.sqrt(torch.nn.functional.avg_pool1d(
            audio_squared,
            kernel_size=window_size,
            stride=window_size // 2,
            padding=window_size // 2
        ).mean(dim=0))

        non_silent = energy > threshold

        if not non_silent.any():
            return audio[:, :window_size]

        non_silent_indices = non_silent.nonzero(as_tuple=True)[0]
        first_non_silent = non_silent_indices[0].item()
        last_non_silent = non_silent_indices[-1].item()

        start_sample = (first_non_silent * window_size // 2) if from_start else 0
        end_sample = ((last_non_silent + 2) * window_size // 2) if from_end else audio.shape[-1]

        start_sample = max(0, min(start_sample, audio.shape[-1]))
        end_sample = max(start_sample, min(end_sample, audio.shape[-1]))

        return audio[:, start_sample:end_sample].squeeze(0)

    def _remove_dc_offset(self, audio: torch.Tensor) -> torch.Tensor:
        """Remove DC offset from audio."""
        if audio.numel() == 0:
            return audio
        dc_offset = audio.mean()
        return audio - dc_offset

    def _apply_fades(self, audio: torch.Tensor, fade_in: bool = True, fade_out: bool = True) -> torch.Tensor:
        """
        Apply fade-in and/or fade-out to prevent pops at audio boundaries.

        Args:
            audio: Audio tensor of shape (channels, samples) or (samples,)
            fade_in: Whether to apply fade-in at start
            fade_out: Whether to apply fade-out at end

        Returns:
            Audio with fades applied
        """
        if audio.numel() == 0:
            return audio

        original_shape = audio.shape
        if audio.dim() == 2:
            audio = audio.squeeze(0)

        fade_samples = int(self.sample_rate * self.fade_duration_sec)

        if audio.shape[-1] < fade_samples * 2:
            return audio.view(original_shape)

        if fade_in:
            fade_in_curve = 0.5 * (1 - torch.cos(torch.linspace(0, np.pi, fade_samples, device=audio.device)))
            audio[:fade_samples] = audio[:fade_samples] * fade_in_curve

        if fade_out:
            fade_out_curve = 0.5 * (1 + torch.cos(torch.linspace(0, np.pi, fade_samples, device=audio.device)))
            audio[-fade_samples:] = audio[-fade_samples:] * fade_out_curve

        return audio.view(original_shape)

    # Gain limits for segment levelling: never boost noise by more than this, and
    # back the gain off rather than let a peak clip.
    MAX_LEVEL_GAIN_DB = 18.0
    LEVEL_PEAK_CEILING = 0.98

    def _level_segment(self, audio: torch.Tensor) -> torch.Tensor:
        """Scale one segment's active speech to ``segment_level_db``.

        Each sentence is a separate generation, so without this adjacent
        sentences landed several dB apart and the drift accumulated across a
        passage while every neighbouring pair stayed under the continuity limit.
        """
        if self.segment_level_db is None:
            return audio
        from .continuity import speech_level

        try:
            level = speech_level(audio.detach().float().cpu().reshape(-1).numpy(), self.sample_rate)
        except ValueError:
            return audio  # Silent output: nothing to level; validation rejects it.
        gain_db = min(self.segment_level_db - level, self.MAX_LEVEL_GAIN_DB)
        gain = 10 ** (gain_db / 20)
        peak = float(audio.abs().max())
        if peak * gain > self.LEVEL_PEAK_CEILING:
            gain = self.LEVEL_PEAK_CEILING / peak
        return audio * gain

    def _smooth_segment_join(self, audio_segments: list[torch.Tensor]) -> torch.Tensor:
        """
        Join audio segments with silence trimming and crossfading for smooth transitions.

        Args:
            audio_segments: List of audio tensors to join

        Returns:
            Single audio tensor with smoothly joined segments
        """
        if len(audio_segments) == 0:
            return None
        if len(audio_segments) == 1:
            audio = audio_segments[0]
            audio = self._trim_silence(audio, from_start=True, from_end=True)
            audio = self._remove_dc_offset(audio)
            audio = self._apply_fades(audio, fade_in=True, fade_out=True)
            return audio

        original_dim = audio_segments[0].dim()
        crossfade_samples = int(self.sample_rate * self.crossfade_duration_sec)

        processed_segments = []

        for i, segment in enumerate(audio_segments):
            if segment.device != torch.device(self.device):
                segment = segment.to(self.device)

            if segment.dim() != original_dim:
                if original_dim == 1 and segment.dim() == 2:
                    segment = segment.squeeze(0)
                elif original_dim == 2 and segment.dim() == 1:
                    segment = segment.unsqueeze(0)

            if i == 0:
                trimmed = self._trim_silence(segment, from_start=False, from_end=True)
            elif i == len(audio_segments) - 1:
                trimmed = self._trim_silence(segment, from_start=True, from_end=False)
            else:
                trimmed = self._trim_silence(segment, from_start=True, from_end=True)

            trimmed = self._remove_dc_offset(trimmed)
            processed_segments.append(trimmed)

        result_segments = []

        for i in range(len(processed_segments)):
            current_segment = processed_segments[i]

            if i == 0:
                if len(processed_segments) > 1 and current_segment.shape[-1] > crossfade_samples:
                    result_segments.append(current_segment[..., :-crossfade_samples])
                else:
                    result_segments.append(current_segment)
            else:
                prev_segment = processed_segments[i - 1]
                overlap_size = min(crossfade_samples, prev_segment.shape[-1], current_segment.shape[-1])

                if overlap_size > 10:
                    prev_tail = prev_segment[..., -overlap_size:]
                    curr_head = current_segment[..., :overlap_size]

                    fade_out = torch.cos(torch.linspace(0, np.pi / 2, overlap_size, device=self.device))
                    fade_in = torch.cos(torch.linspace(np.pi / 2, 0, overlap_size, device=self.device))

                    if prev_tail.dim() == 2:
                        fade_out = fade_out.unsqueeze(0)
                        fade_in = fade_in.unsqueeze(0)

                    crossfaded = prev_tail * fade_out + curr_head * fade_in
                    result_segments.append(crossfaded)

                    if i < len(processed_segments) - 1:
                        if current_segment.shape[-1] > (overlap_size + crossfade_samples):
                            remaining = current_segment[..., overlap_size:-crossfade_samples]
                        else:
                            remaining = current_segment[..., overlap_size:]
                    else:
                        remaining = current_segment[..., overlap_size:]

                    if remaining.shape[-1] > 0:
                        result_segments.append(remaining)

                    if self.inter_sentence_pause_sec > 0 and i < len(processed_segments) - 1:
                        pause_samples = int(self.sample_rate * self.inter_sentence_pause_sec)
                        silence_pause = torch.zeros(pause_samples, device=self.device)
                        result_segments.append(silence_pause)
                else:
                    result_segments.append(current_segment)

        if result_segments:
            try:
                final_audio = torch.cat(result_segments, dim=-1)
                final_audio = self._apply_fades(final_audio, fade_in=True, fade_out=True)
                return final_audio
            except Exception as e:
                logger.warning(f"Error during crossfade concatenation: {e}, falling back to direct concatenation")
                fallback = torch.cat(audio_segments, dim=-1)
                return self._apply_fades(fallback, fade_in=True, fade_out=True)
        else:
            fallback = torch.cat(audio_segments, dim=-1)
            return self._apply_fades(fallback, fade_in=True, fade_out=True)

    def _split_text_into_segments(self, text: str, max_chars: int) -> list[str]:
        """
        Split text into segments at natural break points.

        Args:
            text: Text to split
            max_chars: Maximum characters per segment (ignored when ``split_on`` is None)

        Returns:
            List of text segments
        """
        split_on = getattr(self, 'split_on', ". ")
        if split_on is None:
            return [text.strip()] if text.strip() else []
        sentences = text.split(split_on)
        segments = []
        current_segment = ""

        for sentence in sentences:
            if sentence != sentences[-1]:
                sentence += split_on

            force_split = self.force_sentence_split and len(sentences) > 1

            if force_split or len(current_segment) + len(sentence) > max_chars:
                if current_segment:
                    segments.append(current_segment.strip())
                    current_segment = sentence
                else:
                    if len(sentence) > max_chars:
                        words = sentence.split()
                        current_segment = ""
                        for word in words:
                            if len(current_segment) + len(word) + 1 > max_chars:
                                if current_segment:
                                    segments.append(current_segment.strip())
                                    current_segment = word
                                else:
                                    segments.append(word[:max_chars])
                                    current_segment = ""
                            else:
                                current_segment += " " + word if current_segment else word
                    else:
                        segments.append(sentence.strip())
            else:
                current_segment += sentence

        if current_segment.strip():
            segments.append(current_segment.strip())

        return self._merge_short_segments(segments, max_chars)

    def _merge_short_segments(self, segments: list[str], max_chars: int) -> list[str]:
        """Join segments under ``min_segment_chars`` to the next one, or the last to the previous.

        A three-word opener spoken alone gives the model too little text to
        settle the voice, and too little voiced audio for continuity to measure
        pitch or speaker. Merges never push a segment past ``max_chars``.
        """
        min_chars = getattr(self, 'min_segment_chars', 0)
        if not min_chars or len(segments) < 2:
            return segments
        merged = [segments[0]]
        for segment in segments[1:]:
            joined = f"{merged[-1]} {segment}"
            if len(merged[-1]) < min_chars and len(joined) <= max_chars:
                merged[-1] = joined
            else:
                merged.append(segment)
        if len(merged) > 1 and len(merged[-1]) < min_chars and len(merged[-2]) + 1 + len(merged[-1]) <= max_chars:
            merged[-2:] = [f"{merged[-2]} {merged[-1]}"]
        return merged

    @abstractmethod
    def _generate_audio(self, text: Union[str, List[str]], **kwargs) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        Core audio generation method - implementation specific.

        Args:
            text: Text to synthesize (single string or list)
            **kwargs: Implementation-specific parameters

        Returns:
            Generated audio tensor(s)
        """
        pass

    def _post_process_audio(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Post-process generated audio before validation.

        No-op by default. Override in subclasses for provider-specific
        processing (e.g. loudness normalization).

        Args:
            audio: Raw audio tensor from _generate_audio

        Returns:
            Processed audio tensor
        """
        return audio

    # -- Speed / pitch post-processing ----------------------------------------

    def _apply_speed_pitch(
        self, audio: torch.Tensor, speed: float, pitch_semitones: float,
    ) -> torch.Tensor:
        """Apply speed and/or pitch adjustments to audio.

        Args:
            audio: Audio tensor
            speed: Playback speed multiplier (1.0 = unchanged)
            pitch_semitones: Pitch shift in semitones (0.0 = unchanged)

        Returns:
            Adjusted audio tensor
        """
        if speed != 1.0:
            audio = torchaudio.functional.resample(
                audio.unsqueeze(0) if audio.dim() == 1 else audio,
                int(self.sample_rate * speed),
                self.sample_rate,
            )
            if audio.dim() == 2 and audio.shape[0] == 1:
                audio = audio.squeeze(0)

        if pitch_semitones != 0.0:
            needs_unsqueeze = audio.dim() == 1
            if needs_unsqueeze:
                audio = audio.unsqueeze(0)
            audio = torchaudio.functional.pitch_shift(
                audio, self.sample_rate, pitch_semitones,
            )
            if needs_unsqueeze:
                audio = audio.squeeze(0)

        return audio

    # -- Audio save helpers ----------------------------------------------------

    def _save_wav(self, path: str, audio: torch.Tensor, sample_rate: int) -> None:
        """Save audio tensor as WAV, with stdlib fallback if torchaudio backend is unavailable.

        torchaudio >= 2.6 defaults to the torchcodec backend; this fallback
        uses Python's built-in wave module (no extra dependencies) so saves
        still work in environments that don't have torchcodec installed.
        """
        try:
            torchaudio.save(path, audio, sample_rate)
        except Exception:
            import wave
            audio_np = audio.squeeze(0).cpu().numpy()
            audio_int16 = (np.clip(audio_np, -1.0, 1.0) * 32767).astype(np.int16)
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(audio_int16.tobytes())

    # -- Format conversion ----------------------------------------------------

    @staticmethod
    def _convert_format(wav_path: str, target_format: str) -> str:
        """Convert a WAV file to another format using pydub.

        Args:
            wav_path: Path to the WAV file
            target_format: Target format (mp3, flac, ogg)

        Returns:
            Path to the converted file (original WAV is removed)

        Raises:
            FormatConversionError: If conversion fails
        """
        try:
            from pydub import AudioSegment
        except ImportError:
            raise FormatConversionError(
                "pydub is required for format conversion. "
                "Install with: pip install pydub"
            )

        try:
            seg = AudioSegment.from_wav(wav_path)
            converted_path = wav_path.rsplit('.', 1)[0] + f".{target_format}"
            seg.export(converted_path, format=target_format)
            os.remove(wav_path)
            return converted_path
        except Exception as e:
            raise FormatConversionError(f"Failed to convert to {target_format}: {e}")

    # -- Pipeline extraction ---------------------------------------------------

    def generation_manifest(self, texts, **kwargs):
        """Resolve the complete replay configuration without synthesizing audio."""
        return generation_manifest(self, texts, **kwargs)

    def _acceptance_context(self, continuity):
        from . import __version__
        settings = {name: getattr(self, name, None) for name in (
            'max_iterations', 'max_decay_retries', 'strict_validation', 'accent_drift_threshold',
            'text_similarity_threshold', 'sound_decay_threshold', 'drift_model_path', 'voice_id',
            'reference_audio_path', 'reference_text', 'attn_implementation', 'fast', 'compile_depth',
            'cuda_graph_depth', 'codec_chunk_frames', 'deterministic', 'force_sentence_split',
            'split_on', 'min_segment_chars', 'cfg_scale', 'instruction', 'temperature', 'top_p', 'top_k',
            'crossfade_duration_sec', 'inter_sentence_pause_sec', 'segment_level_db')}
        if continuity is not None:
            from dataclasses import asdict
            settings['continuity'] = asdict(continuity)
        return dict(settings=settings, provider=type(self).__name__, package_version=__version__,
                    package_source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    def _fallback_deficit(self, drift_prob, text_sim, is_text_ok, comparison) -> float:
        """Sum each check's miss as a fraction of its threshold; 0 means every check passed.

        Used to choose among candidates when none passes. Ranking passing
        validators first let an 11-semitone pitch jump ship over a take that
        only drifted slightly in accent, so no check outranks another outright.
        An unmeasured check (classifier unavailable, or text skipped after an
        accent failure) adds nothing.
        """
        accent = (max(0.0, drift_prob - self.accent_drift_threshold) / self.accent_drift_threshold
                  if drift_prob is not None else 0.0)
        text = (max(0.0, self.text_similarity_threshold - text_sim) / self.text_similarity_threshold
                if is_text_ok is False and text_sim is not None else 0.0)
        return accent + text + comparison["score"]

    def _run_pipeline(
        self,
        texts: list[str],
        cancellation_token: CancellationToken,
        progress_callback: Optional[Callable[[str], None]] = None,
        continuity: Optional[ContinuityConfig] = None,
    ) -> list[Optional[Tuple[torch.Tensor, int, dict]]]:
        """Core generation pipeline: phonetic mapping, segmentation, generation,
        validation, and segment joining.

        Returns:
            List of (audio_tensor, segment_count) per text item, or None for failures.
        """
        token = cancellation_token
        token.raise_if_cancelled()
        validator = (ContinuityValidator(continuity, getattr(self, 'reference_audio_path', None))
                     if continuity is not None else None)
        acceptance_context = self._acceptance_context(continuity)
        job = _active_job.get() or dict(id=fingerprint(texts), seed=self.seed)
        acceptance_context['manifest'] = self.generation_manifest(texts, job_id=job['id'], job_seed=job['seed'], continuity=continuity, **job.get('delivery', {}))
        evidence_dir = tempfile.mkdtemp(prefix="rho_tts_evidence_")
        mapped_texts = [self._apply_phonetic_mapping(text) for text in texts]
        results: list[Optional[Tuple[torch.Tensor, int]]] = []

        logger.info(f"Generating audio for {len(mapped_texts)} text item(s)...")

        for idx, text in enumerate(mapped_texts):
            if token.is_cancelled():
                raise CancelledException(f"Cancelled during text item {idx}")

            effective_max_chars = acceptance_context["manifest"]["settings"]["resolved_max_chars"]
            segments = self._split_text_into_segments(text, effective_max_chars)
            logger.info(f"Text item {idx + 1}: {len(text)} chars -> {len(segments)} segment(s)")

            decay_thresh = self.sound_decay_threshold
            max_decay_retries = self.max_decay_retries
            final_audio = None
            audio_segments = []
            decay_ratio = 0.0
            is_decay_ok = True

            rounds = []
            item_predecessor = validator.previous if validator else None
            for decay_attempt in range(max_decay_retries):
                if validator:
                    validator.previous = item_predecessor
                continuity_segments = []
                acceptance_segments = []
                rounds.append(dict(attempt=decay_attempt + 1, segments=acceptance_segments))
                if decay_attempt > 0:
                    logger.warning(
                        f"  Item {idx + 1}: sound decay detected, "
                        f"regenerating all segments "
                        f"(attempt {decay_attempt + 1}/{max_decay_retries})"
                    )

                audio_segments = []
                item_drift_scores = []
                item_text_sim_scores = []
                for seg_idx, segment in enumerate(segments):
                    if token.is_cancelled():
                        raise CancelledException(
                            f"Cancelled during segment {seg_idx + 1} of item {idx + 1}"
                        )

                    logger.info(f"  Segment {seg_idx + 1}/{len(segments)} ({len(segment)} chars)")
                    if progress_callback:
                        progress_callback(f"Generating segment {seg_idx + 1}/{len(segments)}...")

                    # --- Retry/validation loop ---
                    best_audio = None
                    best_drift = float('inf')
                    best_text_sim = None
                    last_audio = None
                    best_score = float("inf")
                    best_features = None
                    selected_attempt = None
                    selected_comparison = None
                    attempts = []
                    accepted_attempts = []
                    exhausted = False
                    selected_record = None

                    for iteration in range(self.max_iterations):
                        if token.is_cancelled():
                            raise CancelledException(
                                f"Cancelled during iteration {iteration} of "
                                f"segment {seg_idx + 1}, item {idx + 1}"
                            )

                        seed = attempt_seed(job["seed"], job["id"], idx, seg_idx, decay_attempt, iteration)
                        _active_seed.set(seed)
                        self._set_seeds()

                        logger.info(f"    Iteration {iteration + 1}: seed {seed}")

                        timings = {}
                        try:
                            # Includes time waiting for prefetched audio. Parallel
                            # decoder work must not be summed across batch rows.
                            raw = _timed(timings, 'generate_wait', self._generate_audio, segment)
                            audio = self._level_segment(raw)
                            del raw
                            last_audio = audio
                        except ValueError:
                            raise  # config error — don't retry
                        except RuntimeError as e:
                            if "out of memory" in str(e).lower() or "length" in str(e).lower():
                                logger.error(f"    Segment {seg_idx + 1} OOM: {e}")
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                accepted_attempts.append(dict(attempt=iteration + 1, seed=seed, timings_s=timings, rejection_reasons=[str(e)], validators={}))
                                continue
                            raise
                        except Exception as e:
                            logger.warning(f"    Segment {seg_idx + 1}: generation error ({e})")
                            accepted_attempts.append(dict(attempt=iteration + 1, seed=seed, timings_s=timings, rejection_reasons=[str(e)], validators={}))
                            continue

                        # Skip validation when max_iterations == 1
                        if self.max_iterations == 1 and not self.strict_validation and validator is None:
                            raw_path = os.path.join(evidence_dir, f"{idx}-{decay_attempt}-{seg_idx}-{iteration}.wav")
                            self._save_wav(raw_path, audio.cpu().reshape(1, -1), self.sample_rate)
                            selected_record = dict(attempt=iteration + 1, seed=seed, timings_s=timings, raw_audio=raw_path,
                                validators={name: dict(status='unavailable', reason='Validation skipped')
                                            for name in ('accent', 'text', 'continuity')},
                                rejection_reasons=['Validation skipped'])
                            accepted_attempts.append(selected_record)
                            best_audio = audio
                            if getattr(self, 'auto_sort_good_dir', None) or getattr(self, 'auto_sort_bad_dir', None):
                                # Run drift detection for auto-sort even without validation retries
                                fd, temp_path = tempfile.mkstemp(suffix=".wav", prefix="rho_tts_validate_")
                                os.close(fd)
                                try:
                                    save_wav = audio.cpu() if audio.device.type != 'cpu' else audio
                                    if save_wav.dim() == 1:
                                        save_wav = save_wav.unsqueeze(0)
                                    self._save_wav(temp_path, save_wav, self.sample_rate)
                                    drift_prob, _ = self._validate_accent_drift(temp_path)
                                    if drift_prob is not None:
                                        self._auto_sort_audio(temp_path, drift_prob)
                                finally:
                                    if os.path.exists(temp_path):
                                        try:
                                            os.remove(temp_path)
                                        except OSError:
                                            pass
                            break

                        temp_path = os.path.join(evidence_dir, f"{idx}-{decay_attempt}-{seg_idx}-{iteration}.wav")
                        drift_prob = None
                        is_voice_ok = None
                        is_text_ok = None
                        text_sim = None
                        transcribed = None
                        comparison = None
                        try:
                            save_wav = audio.cpu() if audio.device.type != 'cpu' else audio
                            if save_wav.dim() == 1:
                                save_wav = save_wav.unsqueeze(0)
                            self._save_wav(temp_path, save_wav, self.sample_rate)

                            drift_prob, is_voice_ok = _timed(timings, 'accent', self._validate_accent_drift, temp_path)
                            if drift_prob is not None:
                                self._auto_sort_audio(temp_path, drift_prob)
                            ranked_drift = drift_prob if drift_prob is not None else float("inf")

                            is_text_ok = None
                            text_sim = None
                            transcribed = None
                            comparison = None

                            if is_voice_ok:
                                is_text_ok, text_sim, transcribed = _timed(timings, 'text', self._validate_text_match,
                                    temp_path, segment
                                )
                                logger.info(
                                    f"      Text similarity: {text_sim:.3f} "
                                    f"(threshold: {self.text_similarity_threshold})"
                                )
                                if not is_text_ok and transcribed:
                                    try:
                                        self._log_text_diff(segment, transcribed)
                                    except Exception as e:
                                        logger.debug(f"Could not compute text diff: {e}")

                            continuity_ok = True
                            if validator:
                                if token.is_cancelled():
                                    raise CancelledException("Cancelled before continuity validation")
                                comparison, features = _timed(timings, 'continuity', validator.evaluate, audio, self.sample_rate)
                                if token.is_cancelled():
                                    raise CancelledException("Cancelled after continuity validation")
                                continuity_ok = comparison["passed"]
                                attempts.append(dict(comparison, attempt=iteration + 1,
                                                     voice_passed=is_voice_ok, text_passed=is_text_ok))
                                # Rank by how far each check missed, on one scale; earliest wins ties.
                                score = (self._fallback_deficit(drift_prob, text_sim, is_text_ok, comparison),
                                         ranked_drift)
                                if selected_attempt is None or score < best_score:
                                    best_score = score
                                    best_audio = audio.clone()
                                    best_drift = ranked_drift
                                    best_text_sim = text_sim
                                    best_features = features
                                    selected_attempt = iteration + 1
                                    selected_comparison = attempts[-1]

                            def verdict(passed, available, **details):
                                return dict(status=('pass' if passed else 'fail') if available else 'unavailable', **details)
                            checks = dict(
                                accent=verdict(is_voice_ok, drift_prob is not None, score=drift_prob, threshold=self.accent_drift_threshold),
                                text=verdict(is_text_ok, transcribed is not None, score=text_sim, threshold=self.text_similarity_threshold, transcript=transcribed),
                                continuity=verdict(continuity_ok, comparison is not None, evidence=comparison),
                            )
                            if drift_prob is not None and not is_voice_ok:
                                # Text is only checked once accent passes; the accent failure is the reason.
                                checks['text'] = dict(checks['text'], status='skipped', reason='accent failed')
                            rejection_reasons = [f"{name} {'failed' if check['status'] == 'fail' else check['status']}" for name, check in checks.items()
                                                 if check['status'] not in ('pass', 'skipped') and (name != 'continuity' or validator)]
                            record = dict(attempt=iteration + 1, seed=seed, timings_s=timings, raw_audio=temp_path,
                                          validators=checks, rejection_reasons=rejection_reasons)
                            accepted_attempts.append(record)
                            if validator:
                                if selected_attempt == iteration + 1:
                                    selected_record = record
                            elif selected_record is None or ranked_drift < best_drift:
                                selected_record = record
                                best_audio = audio.clone()
                                best_drift = ranked_drift
                                best_text_sim = text_sim
                            if is_voice_ok and is_text_ok and continuity_ok:
                                selected_record = record
                                best_drift = ranked_drift
                                best_text_sim = text_sim
                                logger.info(
                                    f"    Segment {seg_idx + 1} valid after "
                                    f"{iteration + 1} iteration(s)"
                                )
                                best_audio = audio
                                break

                            reasons = []
                            if not is_voice_ok:
                                reasons.append(f"drift={drift_prob}")
                            if not continuity_ok:
                                reasons.append(f"audio continuity ({', '.join(comparison['misses'])})")
                            if is_text_ok is False:
                                reasons.append(f"text={text_sim:.3f}")
                            logger.warning(
                                f"    Segment {seg_idx + 1} invalid: "
                                f"{', '.join(reasons)}, retrying "
                                f"({iteration + 1}/{self.max_iterations})"
                            )
                        except CancelledException:
                            raise
                        except Exception as exc:
                            accepted_attempts.append(dict(attempt=iteration + 1, seed=seed, timings_s=timings,
                                raw_audio=temp_path, rejection_reasons=[str(exc)],
                                validators=dict(
                                    accent=dict(status=('pass' if is_voice_ok else 'fail') if drift_prob is not None else 'unavailable', score=drift_prob),
                                    text=dict(status=('pass' if is_text_ok else 'fail') if transcribed is not None else 'unavailable', score=text_sim, transcript=transcribed),
                                    continuity=dict(status=('pass' if comparison['passed'] else 'fail') if comparison is not None else 'unavailable', reason=str(exc)),
                                )))
                            if isinstance(exc, ValidationError) or self.strict_validation or validator is not None:
                                acceptance_segments.append(dict(segment=seg_idx + 1, accepted=False,
                                    selected_attempt=None, attempts=accepted_attempts, fallback_reasons=[str(exc)]))
                                evidence = dict(**acceptance_context, accepted=False, rounds=rounds, segments=acceptance_segments)
                                if isinstance(exc, ValidationError):
                                    exc.acceptance = evidence
                                    raise
                                raise ValidationError(f"Segment {seg_idx + 1}: validation error: {exc}",
                                                      acceptance=evidence) from exc
                            logger.warning(f"    Segment {seg_idx + 1}: validation error ({exc})")

                        del audio
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:  # for/else: runs when the loop exhausts without a break
                        exhausted = True
                        if self.strict_validation or (continuity is not None and not continuity.allow_fallback):
                            raise ValidationError(
                                f"Segment {seg_idx + 1} failed speech validation after "
                                f"{self.max_iterations} attempts; audio was not accepted.",
                                acceptance=dict(**acceptance_context, accepted=False, rounds=rounds, segments=acceptance_segments + [dict(
                                    segment=seg_idx + 1, accepted=False, selected_attempt=None,
                                    attempts=accepted_attempts, fallback_reasons=['retries exhausted'])])
                            )
                        if best_audio is not None:
                            logger.warning(
                                f"    Segment {seg_idx + 1}: max iterations reached, "
                                f"returning best (drift={best_drift:.3f})"
                            )
                        elif last_audio is not None:
                            best_audio = last_audio
                            logger.warning(
                                f"    Segment {seg_idx + 1}: max iterations reached, "
                                f"returning last audio"
                            )

                    if selected_record is not None:
                        failures = list(selected_record['rejection_reasons'])
                        if exhausted:
                            failures.append('retries exhausted')
                        acceptance_segments.append(dict(segment=seg_idx + 1, text=segment,
                            selected_attempt=selected_record['attempt'], validators=selected_record['validators'],
                            accepted=not failures, fallback_reasons=failures, attempts=accepted_attempts))
                    else:
                        acceptance_segments.append(dict(segment=seg_idx + 1, text=segment,
                            selected_attempt=None, validators={}, accepted=False,
                            fallback_reasons=['No validated candidate', 'retries exhausted'], attempts=accepted_attempts))
                    if validator:
                        if best_features is None:
                            raise ValidationError(f"Segment {seg_idx + 1}: no continuity-validated candidate",
                                acceptance=dict(**acceptance_context, accepted=False, rounds=rounds, segments=acceptance_segments))
                        validator.advance(best_features)
                        continuity_segments.append(dict(
                            segment=seg_idx + 1, attempts=attempts,
                            selected_attempt=selected_attempt,
                            passed=selected_comparison["passed"],
                            fallback=not all((selected_comparison["voice_passed"],
                                              selected_comparison["text_passed"],
                                              selected_comparison["passed"])),
                        ))
                    if best_audio is not None:
                        audio_segments.append(best_audio)
                        if best_drift != float('inf'):
                            item_drift_scores.append(best_drift)
                        if best_text_sim is not None:
                            item_text_sim_scores.append(best_text_sim)
                    else:
                        logger.error(f"  Segment {seg_idx + 1} failed to generate")

                if not audio_segments:
                    break

                final_audio = self._smooth_segment_join(audio_segments)

                if final_audio is None:
                    break

                try:
                    final_audio = self._post_process_audio(final_audio)
                    rounds[-1]['post_processing'] = dict(status='pass')
                except Exception as e:
                    rounds[-1]['post_processing'] = dict(status='unavailable', reason=str(e))
                    logger.warning(
                        f"  Item {idx + 1}: post-processing failed ({e}), "
                        f"using raw audio"
                    )

                # Validate sound decay on the full post-processed audio
                decay_ratio, is_decay_ok = _timed(rounds[-1].setdefault('timings_s', {}), 'decay',
                                                  self._validate_sound_decay, final_audio)
                logger.info(
                    f"  Item {idx + 1} sound decay ratio: {decay_ratio:.3f} "
                    f"(threshold: {decay_thresh})"
                )

                rounds[-1]['sound_decay'] = dict(status='pass' if is_decay_ok else 'fail',
                    score=decay_ratio, threshold=decay_thresh)
                if is_decay_ok:
                    break
            else:
                if final_audio is not None and not is_decay_ok:
                    if self.strict_validation:
                        raise ValidationError(
                            f"Sound decay validation failed after {max_decay_retries} attempts.",
                            acceptance=dict(**acceptance_context, accepted=False, rounds=rounds, segments=acceptance_segments,
                                            fallback_reasons=['sound decay failed', 'decay retries exhausted'])
                        )
                    logger.warning(
                        f"  Item {idx + 1}: sound decay persisted after "
                        f"{max_decay_retries} attempt(s) "
                        f"(ratio={decay_ratio:.3f}, threshold={decay_thresh}), "
                        f"returning best available audio"
                    )

            if final_audio is None or not audio_segments:
                logger.error(f"Item {idx + 1} failed: no audio generated")
                results.append(None)
                continue

            metadata = dict(acceptance=dict(schema_version=1,
                accepted=all(seg['accepted'] for seg in acceptance_segments) and is_decay_ok
                         and rounds[-1]['post_processing']['status'] == 'pass',
                segments=acceptance_segments, rounds=rounds, selected_round=decay_attempt + 1,
                validators=dict(sound_decay=rounds[-1].get('sound_decay', dict(status='unavailable'))),
                **acceptance_context,
                fallback_reasons=([] if is_decay_ok else ['sound decay failed', 'decay retries exhausted'])
                    + ([] if rounds[-1]['post_processing']['status'] == 'pass' else ['post-processing failed'])))
            if validator:
                metadata["continuity"] = dict(
                    passed=all(segment["passed"] for segment in continuity_segments),
                    segments=continuity_segments,
                )
            if item_drift_scores:
                metadata["drift_prob"] = max(item_drift_scores)
            if item_text_sim_scores:
                metadata["text_similarity"] = min(item_text_sim_scores)
            metadata["decay_ratio"] = decay_ratio
            results.append((final_audio, len(audio_segments), metadata))

        return results

    # -- Unified generate() ----------------------------------------------------

    @scoped_generation
    def generate(
        self,
        texts: Union[str, List[str]],
        output_path: Optional[str] = None,
        cancellation_token: Optional[CancellationToken] = None,
        format: str = "wav",
        speed: float = 1.0,
        pitch_semitones: float = 0.0,
        progress_callback: Optional[Callable[[str], None]] = None,
        continuity: Optional[ContinuityConfig] = None,
    ) -> Union[Optional[GenerationResult], Optional[List[Optional[GenerationResult]]]]:
        """
        Generate audio from text.

        Accepts a single string or a list of strings. Applies phonetic mapping,
        splits long texts into segments, generates and validates each segment,
        joins segments with crossfading.

        When ``output_path`` is provided, audio is saved to disk.
        When omitted, audio is returned in-memory only.

        Args:
            texts: Text to synthesize — a single string or a list of strings.
            output_path: When *texts* is a single string, the exact file path
                to write (e.g. ``"out.wav"``). When *texts* is a list, a base
                path — individual files are saved as ``"{output_path}_{idx}.wav"``.
                When ``None``, returns in-memory audio only.
            cancellation_token: Optional token for cooperative cancellation.
            format: Output audio format ("wav", "mp3", "flac", "ogg").
            speed: Playback speed multiplier (1.0 = unchanged).
            pitch_semitones: Pitch shift in semitones (0.0 = unchanged).
            continuity: Optional adjacent-segment validation context. Uses max_iterations
                for retries and returns evidence in GenerationResult.continuity.
                Measurements precede joining, post-processing, and speed/pitch changes.

        Returns:
            * Single string mode: ``GenerationResult``, or ``None`` on failure.
            * List mode: list of ``GenerationResult`` (``None`` for failed items),
              or ``None`` if all items failed.
        """
        if format not in _SUPPORTED_FORMATS:
            raise FormatConversionError(
                f"Unsupported format '{format}'. Supported: {', '.join(sorted(_SUPPORTED_FORMATS))}"
            )

        _single_mode = isinstance(texts, str)
        if _single_mode:
            texts = [texts]

        try:
            token = cancellation_token or CancellationToken()

            context = {"continuity": continuity} if continuity is not None else {}
            pipeline_results = self._run_pipeline(texts, token, progress_callback, **context)

            output_results: list[Optional[GenerationResult]] = []

            for idx, pipeline_item in enumerate(pipeline_results):
                if pipeline_item is None:
                    output_results.append(None)
                    continue

                final_audio, segments_count, metadata = pipeline_item

                # Apply speed/pitch
                if speed != 1.0 or pitch_semitones != 0.0:
                    final_audio = self._apply_speed_pitch(final_audio, speed, pitch_semitones)

                # Compute duration
                audio_for_duration = final_audio
                if audio_for_duration.dim() == 2:
                    num_samples = audio_for_duration.shape[-1]
                else:
                    num_samples = audio_for_duration.numel()
                duration_sec = num_samples / self.sample_rate

                if metadata.get("acceptance", {}).get("manifest"):
                    metadata["acceptance"]["manifest"]["delivery"] = dict(format=format, speed=speed, pitch_semitones=pitch_semitones)
                result = GenerationResult(
                    audio=final_audio,
                    sample_rate=self.sample_rate,
                    duration_sec=duration_sec,
                    segments_count=segments_count,
                    format=format,
                    drift_prob=metadata.get("drift_prob"),
                    text_similarity=metadata.get("text_similarity"),
                    decay_ratio=metadata.get("decay_ratio"),
                    continuity=metadata.get("continuity"),
                    acceptance=metadata.get("acceptance"),
                )

                # Save to disk if output_path provided
                if output_path is not None:
                    try:
                        item_path = output_path if _single_mode else f"{output_path}_{idx}.wav"
                        final_wav = final_audio.cpu() if final_audio.device.type != 'cpu' else final_audio
                        if final_wav.dim() == 1:
                            final_wav = final_wav.unsqueeze(0)

                        # Always save as WAV first
                        if format != "wav":
                            wav_path = item_path.rsplit('.', 1)[0] + ".wav" if '.' in item_path else item_path + ".wav"
                        else:
                            wav_path = item_path

                        self._save_wav(wav_path, final_wav, self.sample_rate)

                        if format != "wav":
                            item_path = self._convert_format(wav_path, format)

                        result.path = item_path
                        if result.acceptance is not None:
                            artifact_dir = os.path.abspath(item_path + '.evidence')
                            os.makedirs(artifact_dir, exist_ok=True)
                            for round_record in result.acceptance['rounds']:
                                for segment_record in round_record['segments']:
                                    for attempt_record in segment_record['attempts']:
                                        source = attempt_record.get('raw_audio')
                                        if source:
                                            destination = os.path.join(artifact_dir, os.path.basename(source))
                                            shutil.move(source, destination)
                                            attempt_record['raw_audio'] = destination
                            result.acceptance['delivered_audio'] = os.path.abspath(item_path)
                            result.acceptance['delivery_settings'] = dict(speed=speed, pitch_semitones=pitch_semitones, format=format)
                            with open(item_path + '.acceptance.json', 'w') as evidence_file:
                                json.dump(result.acceptance, evidence_file, indent=2)
                        logger.info(f"Item {idx + 1} saved: {item_path}")

                        del final_wav
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    except FormatConversionError:
                        raise
                    except Exception as e:
                        logger.error(f"Failed to save audio for item {idx}: {e}")
                        # Still return the result with audio but no path
                        result.path = None

                output_results.append(result)

            successful = sum(1 for r in output_results if r is not None)
            failed = len(output_results) - successful

            if failed > 0:
                logger.warning(f"{failed}/{len(output_results)} text item(s) failed to generate")

            if successful == 0:
                logger.error("All text items failed to generate")
                return None

            logger.info(f"Successfully generated {successful}/{len(output_results)} audio file(s)")

            if _single_mode:
                return output_results[0]
            return output_results

        except CancelledException as e:
            logger.warning(f"Generation cancelled: {e}")
            return None
        except (FormatConversionError, ValidationError, ValueError):
            raise
        except Exception as e:
            logger.error(f"Error in TTS generation: {e}")
            traceback.print_exc()
            return None

    # -- Async API -------------------------------------------------------------

    async def async_generate(
        self,
        texts: Union[str, List[str]],
        output_path: Optional[str] = None,
        cancellation_token: Optional[CancellationToken] = None,
        format: str = "wav",
        speed: float = 1.0,
        pitch_semitones: float = 0.0,
        progress_callback: Optional[Callable[[str], None]] = None,
        continuity: Optional[ContinuityConfig] = None,
        job_id: Optional[str] = None,
        job_seed: Optional[int] = None,
    ) -> Union[Optional[GenerationResult], Optional[List[Optional[GenerationResult]]]]:
        """Async wrapper around generate(). Runs inference in a thread executor."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.generate(
                texts,
                output_path=output_path,
                cancellation_token=cancellation_token,
                format=format,
                speed=speed,
                pitch_semitones=pitch_semitones,
                progress_callback=progress_callback,
                continuity=continuity, job_id=job_id, job_seed=job_seed,
            ),
        )

    # -- Streaming API ---------------------------------------------------------

    def stream(
        self,
        text: str,
        cancellation_token: Optional[CancellationToken] = None,
        speed: float = 1.0,
        pitch_semitones: float = 0.0,
    ) -> Generator[GenerationResult, None, None]:
        """Yield one GenerationResult per text segment as generated.

        Unlike generate(), this does not crossfade between segments —
        each segment is returned independently as soon as it's ready.

        Args:
            text: Text to synthesize (single string only).
            cancellation_token: Optional token for cooperative cancellation.
            speed: Playback speed multiplier.
            pitch_semitones: Pitch shift in semitones.

        Yields:
            GenerationResult with audio tensor for each segment.
        """
        token = cancellation_token or CancellationToken()
        mapped_text = self._apply_phonetic_mapping(text)
        effective_max_chars = self._compute_max_chars()
        segments = self._split_text_into_segments(mapped_text, effective_max_chars)

        for seg_idx, segment in enumerate(segments):
            if token.is_cancelled():
                return

            self._set_seeds()
            try:
                raw = self._generate_audio(segment)
                audio = self._post_process_audio(raw)
            except Exception as e:
                logger.warning(f"Segment {seg_idx + 1} failed: {e}")
                continue

            # Trim and clean up
            audio = self._trim_silence(audio, from_start=True, from_end=True)
            audio = self._remove_dc_offset(audio)
            audio = self._apply_fades(audio, fade_in=True, fade_out=True)

            # Apply speed/pitch
            if speed != 1.0 or pitch_semitones != 0.0:
                audio = self._apply_speed_pitch(audio, speed, pitch_semitones)

            if audio.dim() == 2:
                num_samples = audio.shape[-1]
            else:
                num_samples = audio.numel()

            yield GenerationResult(
                audio=audio,
                sample_rate=self.sample_rate,
                duration_sec=num_samples / self.sample_rate,
                segments_count=1,
                format="wav",
            )

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        """Get the sample rate for this TTS implementation."""
        pass
