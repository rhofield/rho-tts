"""
Gradio event-handler callbacks for the rho-tts web UI.

Each function here is wired to a Gradio component event in app.py.
They bridge between Gradio's string/list/DataFrame world and the
rho-tts backend (TTSFactory, BaseTTS, CancellationToken).
"""

import logging
import os
import queue
import threading
import time
import uuid
import wave
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..cancellation import CancelledException
from .config import (
    BUILTIN_VOICES,
    AppConfig,
    GenerationRecord,
    ModelConfig,
    VoiceProfile,
    copy_voice_audio,
    get_builtin_voice,
    get_phonetic_key,
    get_provider_model_defaults,
    is_model_cached,
)
from .session import SessionContext
from .state import AppState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Generate tab
# ---------------------------------------------------------------------------


def _get_audio_duration(path: str) -> Optional[float]:
    """Return duration in seconds from an audio file, or None on error."""
    try:
        with wave.open(path, "rb") as wf:
            return wf.getnframes() / wf.getframerate()
    except Exception:
        pass
    try:
        from pydub import AudioSegment
        seg = AudioSegment.from_file(path)
        return len(seg) / 1000.0
    except Exception:
        return None


def generate_audio(
    state: AppState,
    model_id: str,
    voice_id: str,
    text: str,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
    format: str = "wav",
    session: Optional[SessionContext] = None,
    instruction: Optional[str] = None,
    cfg_scale: Optional[float] = None,
):
    """
    Generator that runs TTS generation, yielding progress updates.

    Yields:
        (output_path_or_None, status_message)
    """
    if not model_id:
        yield None, "Please select a model."
        return
    if not text.strip():
        yield None, "Please enter text to generate."
        return

    cfg = session.config if session else state.config
    model_cfg = cfg.models.get(model_id)
    voice_cfg: Optional[VoiceProfile] = None
    if voice_id:
        voice_cfg = get_builtin_voice(voice_id) or cfg.voices.get(voice_id)

    if model_cfg is None:
        yield None, f"Model '{model_id}' not found in config."
        return

    # Validate: Qwen Base models need reference audio (voice cloning).
    if (
        model_cfg.provider == "qwen"
        and not _is_custom_voice_model(model_cfg)
        and (voice_cfg is None or voice_cfg.reference_audio is None)
    ):
        yield None, (
            "This Qwen Base model requires a voice with reference audio. "
            "Add a custom voice with reference audio, or switch to a CustomVoice model."
        )
        return

    # Validate: Qwen CustomVoice models need a named speaker, not reference audio.
    if (
        model_cfg.provider == "qwen"
        and _is_custom_voice_model(model_cfg)
        and voice_cfg is not None
        and not voice_cfg.speaker
    ):
        yield None, (
            "This CustomVoice model requires a built-in speaker voice (e.g. Vivian, Ryan). "
            "Voice cloning with reference audio is only supported on Base models."
        )
        return

    try:
        delivery = {}
        if model_cfg.provider == "breeze":
            if instruction is not None:
                if not instruction.strip():
                    yield None, "Enter a delivery instruction or select a preset."
                    return
                delivery["instruction"] = instruction.strip()
            if cfg_scale is not None:
                delivery["cfg_scale"] = float(cfg_scale)
        tts = state.get_or_create_tts(model_cfg, voice_cfg, config=cfg, delivery=delivery)
    except Exception as e:
        yield None, f"Failed to initialize TTS: {e}"
        return

    token = session.new_cancellation_token() if session else state.new_cancellation_token()

    out_dir = session.output_dir if session else state.config.output_dir
    os.makedirs(out_dir, exist_ok=True)
    timestamp = int(time.time())
    voice_label = voice_id or "default"
    output_path = os.path.join(
        out_dir, f"gen_{voice_label}_{timestamp}.{format}",
    )

    yield None, "Starting generation..."

    # Background thread + queue pattern for progress streaming
    q = queue.Queue()

    def on_progress(msg: str):
        q.put(("progress", msg))

    def run():
        try:
            result = tts.generate(
                text, output_path, cancellation_token=token,
                speed=speed, pitch_semitones=pitch_semitones,
                format=format, progress_callback=on_progress,
            )
            # generate() catches CancelledException internally and returns None,
            # so check the token to distinguish cancellation from failure.
            if result is None and token.is_cancelled():
                q.put(("cancelled", None))
            else:
                q.put(("done", result))
        except Exception as e:
            logger.exception("Generation error")
            q.put(("error", e))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    while True:
        kind, data = q.get()
        if kind == "progress":
            yield None, data
        elif kind == "done":
            result = data
            if result is None:
                yield None, "Generation failed — no audio produced. Check logs for details."
                return

            result_path = result.path if hasattr(result, 'path') else result
            if result_path is None:
                yield None, "Generation failed — no audio saved. Check logs for details."
                return

            voice_name = voice_cfg.name if voice_cfg else ""

            duration = None
            if hasattr(result, 'duration_sec') and result.duration_sec > 0:
                duration = result.duration_sec
            else:
                duration = _get_audio_duration(result_path)

            record = GenerationRecord(
                id=uuid.uuid4().hex[:12],
                timestamp=time.time(),
                audio_path=result_path,
                text=text,
                model_id=model_id,
                model_name=model_cfg.name,
                voice_id=voice_id or None,
                voice_name=voice_name,
                provider=model_cfg.provider,
                duration_sec=duration,
                format=format,
            )
            if session:
                session.add_generation_record(record)
            else:
                state.add_generation_record(record)

            # Build status with validation scores
            status = f"Generated: {os.path.basename(result_path)}"
            score_parts = []
            if hasattr(result, 'drift_prob') and result.drift_prob is not None:
                score_parts.append(f"Drift: {result.drift_prob:.3f}")
            if hasattr(result, 'text_similarity') and result.text_similarity is not None:
                score_parts.append(f"Similarity: {result.text_similarity:.2f}")
            if score_parts:
                status += " | " + " | ".join(score_parts)

            yield result_path, status
            return
        elif kind == "cancelled":
            yield None, "Generation cancelled."
            return
        elif kind == "error":
            yield None, f"Generation error: {data}"
            return


def cancel_generation(state: AppState, session: Optional[SessionContext] = None) -> str:
    """Cancel the currently running generation."""
    if session:
        session.cancel_generation()
    else:
        state.cancel_generation()
    return "Cancelling..."


# ---------------------------------------------------------------------------
# Per-voice+model parameters
# ---------------------------------------------------------------------------

PARAM_DEFAULTS = {
    "seed": 789,
    "max_iterations": 10,
    "accent_drift_threshold": 0.17,
    "text_similarity_threshold": 0.85,
    # chatterbox-only
    "temperature": 1.0,
    "cfg_weight": 0.6,
    # breeze-only
    "instruction": "Speak clearly and naturally.",
    "cfg_scale": 1.0,
}


def load_model_voice_params(
    state: AppState,
    voice_id: Optional[str],
    model_id: Optional[str],
    config: Optional[AppConfig] = None,
) -> tuple:
    """
    Load per-voice+model parameter overrides.

    Returns:
        (seed, max_iterations, accent_drift_threshold, text_similarity_threshold,
         temperature, cfg_weight, instruction, cfg_scale, label,
         is_chatterbox, is_breeze)
    """
    cfg = config or state.config

    model_cfg = cfg.models.get(model_id)
    if model_cfg is None:
        return (
            PARAM_DEFAULTS["seed"],
            PARAM_DEFAULTS["max_iterations"],
            PARAM_DEFAULTS["accent_drift_threshold"],
            PARAM_DEFAULTS["text_similarity_threshold"],
            PARAM_DEFAULTS["temperature"],
            PARAM_DEFAULTS["cfg_weight"],
            PARAM_DEFAULTS["instruction"],
            PARAM_DEFAULTS["cfg_scale"],
            "Select a voice and model to load parameters.",
            False,
            False,
        )

    is_chatterbox = model_cfg.provider == "chatterbox"
    is_breeze = model_cfg.provider == "breeze"

    # Fall back chain: saved overrides → model params → provider defaults
    key = get_phonetic_key(voice_id, model_id)
    saved = cfg.model_voice_params.get(key, {})

    def _get(param: str):
        if param in saved:
            return saved[param]
        if param in model_cfg.params:
            return model_cfg.params[param]
        return PARAM_DEFAULTS[param]

    voice_name = voice_id or "default voice"
    model_name = model_id
    builtin = get_builtin_voice(voice_id)
    if builtin:
        voice_name = builtin.name
    elif voice_id in cfg.voices:
        voice_name = cfg.voices[voice_id].name
    if model_id in cfg.models:
        model_name = cfg.models[model_id].name

    label = f"Parameters for: {voice_name} + {model_name}"
    return (
        _get("seed"),
        _get("max_iterations"),
        _get("accent_drift_threshold"),
        _get("text_similarity_threshold"),
        _get("temperature"),
        _get("cfg_weight"),
        _get("instruction"),
        _get("cfg_scale"),
        label,
        is_chatterbox,
        is_breeze,
    )


def save_model_voice_params(
    state: AppState,
    voice_id: Optional[str],
    model_id: Optional[str],
    seed: Optional[float],
    max_iterations: Optional[float],
    accent_drift_threshold: Optional[float],
    text_similarity_threshold: Optional[float],
    temperature: Optional[float],
    cfg_weight: Optional[float],
    instruction: Optional[str] = None,
    cfg_scale: Optional[float] = None,
    session: Optional[SessionContext] = None,
) -> str:
    """Save per-voice+model parameter overrides to config."""
    if not voice_id or not model_id:
        return "Select a voice and model first."

    ctx = session or state
    cfg = ctx.config

    def _val(key, cast, raw):
        return cast(raw) if raw is not None else PARAM_DEFAULTS[key]

    key = get_phonetic_key(voice_id, model_id)
    cfg.model_voice_params[key] = {
        "seed":                     _val("seed", int, seed),
        "max_iterations":           _val("max_iterations", int, max_iterations),
        "accent_drift_threshold":   _val("accent_drift_threshold", float, accent_drift_threshold),
        "text_similarity_threshold": _val("text_similarity_threshold", float, text_similarity_threshold),
        "temperature":              _val("temperature", float, temperature),
        "cfg_weight":               _val("cfg_weight", float, cfg_weight),
        "instruction":              _val("instruction", str, instruction),
        "cfg_scale":                _val("cfg_scale", float, cfg_scale),
    }
    ctx.save()
    state.invalidate_tts()
    return "Parameters saved."


# ---------------------------------------------------------------------------
# Phonetic mapping
# ---------------------------------------------------------------------------

def load_phonetic_mapping(
    state: AppState,
    voice_id: str,
    model_id: str,
    config: Optional[AppConfig] = None,
) -> tuple[list[list[str]], str]:
    """
    Load phonetic mappings for a voice+model pair.

    Returns:
        (rows_for_dataframe, label_string)
    """
    cfg = config or state.config

    if not voice_id or not model_id:
        return [], ""

    key = get_phonetic_key(voice_id, model_id)
    mapping = cfg.phonetic_mappings.get(key, {})
    rows = [[word, pron] for word, pron in mapping.items()]

    voice_name = voice_id
    model_name = model_id
    if voice_id in cfg.voices:
        voice_name = cfg.voices[voice_id].name
    if model_id in cfg.models:
        model_name = cfg.models[model_id].name

    label = f"Mappings for: {voice_name} + {model_name}"
    return rows, label


def save_phonetic_mapping(
    state: AppState,
    voice_id: str,
    model_id: str,
    dataframe_data: list[list[str]],
    session: Optional[SessionContext] = None,
) -> str:
    """Save edited phonetic mappings back to config and persist to disk."""
    if not voice_id or not model_id:
        return "Select a voice and model first."

    ctx = session or state
    cfg = ctx.config

    key = get_phonetic_key(voice_id, model_id)
    mapping = {}
    for row in dataframe_data:
        if len(row) >= 2 and row[0] and row[0].strip():
            mapping[row[0].strip()] = row[1].strip() if row[1] else ""

    cfg.phonetic_mappings[key] = mapping
    ctx.save()

    # Invalidate cached TTS so next generation picks up new mappings
    state.invalidate_tts()

    return f"Saved {len(mapping)} mapping(s)."


# ---------------------------------------------------------------------------
# Voice management
# ---------------------------------------------------------------------------

def add_voice(
    state: AppState,
    display_name: str,
    audio_path: Optional[str],
    reference_text: str,
    language: str = "English",
    description: Optional[str] = None,
    session: Optional[SessionContext] = None,
) -> tuple[list[list[str]], str]:
    """
    Add or update a voice profile.

    Returns:
        (updated_voices_table, status_message)
    """
    ctx = session or state
    cfg = ctx.config

    if not display_name or not display_name.strip():
        return _voices_table(cfg), "Display name is required."
    if not audio_path:
        return _voices_table(cfg), "Reference audio is required."

    voice_id = uuid.uuid4().hex[:12]
    display_name = display_name.strip()

    # Copy audio into managed directory (session temp dir in multi-user mode)
    dest_dir = session.output_dir if session else None
    try:
        managed_path = copy_voice_audio(audio_path, voice_id, dest_dir=dest_dir)
    except Exception as e:
        return _voices_table(cfg), f"Failed to copy audio: {e}"

    profile = VoiceProfile(
        id=voice_id,
        name=display_name,
        reference_audio=managed_path,
        reference_text=reference_text.strip() if reference_text else None,
        language=language,
        description=description.strip() if description else None,
    )
    cfg.voices[voice_id] = profile
    ctx.save()
    state.invalidate_tts()

    return _voices_table(cfg), f"Voice '{display_name}' saved."


def delete_voice(
    state: AppState, voice_id: str, session: Optional[SessionContext] = None,
) -> tuple[list[list[str]], str]:
    """Delete a voice profile by ID."""
    ctx = session or state
    cfg = ctx.config

    if not voice_id or voice_id not in cfg.voices:
        return _voices_table(cfg), "Select a voice to delete."

    profile = cfg.voices.pop(voice_id)

    # Remove associated phonetic mappings
    keys_to_remove = [k for k in cfg.phonetic_mappings if k.startswith(f"{voice_id}::")]
    for k in keys_to_remove:
        del cfg.phonetic_mappings[k]

    # Remove associated voice+model params
    keys_to_remove = [k for k in cfg.model_voice_params if k.startswith(f"{voice_id}::")]
    for k in keys_to_remove:
        del cfg.model_voice_params[k]

    ctx.save()
    state.invalidate_tts()
    return _voices_table(cfg), f"Deleted voice '{profile.name}'."


def _voices_table(config: AppConfig) -> list[list[str]]:
    """Build the voices table data for Gradio Dataframe."""
    return [
        [v.id, v.name, v.reference_audio, v.reference_text or "", v.language, v.description or ""]
        for v in config.voices.values()
    ]


def load_voice_for_edit(
    state: AppState, voice_id: str,
    config: Optional[AppConfig] = None,
) -> tuple[str, str, str, str]:
    """Load a saved voice's current values into the edit form.

    Returns:
        (name, language, description, reference_text)
    """
    cfg = config or state.config

    if not voice_id or voice_id not in cfg.voices:
        return "", "English", "", ""

    v = cfg.voices[voice_id]
    return v.name, v.language, v.description or "", v.reference_text or ""


def edit_voice(
    state: AppState,
    voice_id: str,
    new_name: Optional[str],
    language: str,
    description: Optional[str],
    reference_text: Optional[str],
    session: Optional[SessionContext] = None,
) -> tuple[list[list[str]], str]:
    """Update an existing voice profile.

    Returns:
        (updated_voices_table, status_message)
    """
    ctx = session or state
    cfg = ctx.config

    if not voice_id or voice_id not in cfg.voices:
        return _voices_table(cfg), "Select a voice to edit."

    v = cfg.voices[voice_id]

    if new_name and new_name.strip():
        v.name = new_name.strip()
    if language:
        v.language = language
    v.description = description.strip() if description and description.strip() else None
    v.reference_text = reference_text.strip() if reference_text and reference_text.strip() else None

    ctx.save()
    state.invalidate_tts()

    return _voices_table(cfg), f"Voice '{v.name}' updated."


# ---------------------------------------------------------------------------
# Model management
# ---------------------------------------------------------------------------

def add_model(
    state: AppState,
    provider: str,
    model_name: str,
    max_iterations: Optional[int],
    accent_drift_threshold: Optional[float],
    text_similarity_threshold: Optional[float],
    custom_name: Optional[str] = None,
    session: Optional[SessionContext] = None,
) -> tuple[list[list[str]], str]:
    """
    Add a model configuration from the provider catalog.

    Generates a UUID as the internal model ID. Merges catalog defaults
    with any user-overridden threshold values.

    Returns:
        (updated_models_table, status_message)
    """
    ctx = session or state
    cfg = ctx.config

    if not provider:
        return _models_table(cfg), "Please select a provider."
    if not model_name:
        return _models_table(cfg), "Please select a model."

    # Start from catalog defaults, then override thresholds
    params = get_provider_model_defaults(provider, model_name)

    # Identity-based duplicate check: compare model_path (Qwen) or implementation (Chatterbox)
    identity_key = params.get("model_path") or params.get("implementation")
    if identity_key:
        for existing in cfg.models.values():
            existing_identity = existing.params.get("model_path") or existing.params.get("implementation")
            if existing.provider == provider and existing_identity == identity_key:
                return _models_table(cfg), f"This model is already added as '{existing.name}'."

    if max_iterations is not None and max_iterations > 0:
        params["max_iterations"] = int(max_iterations)
    if accent_drift_threshold is not None:
        params["accent_drift_threshold"] = float(accent_drift_threshold)
    if text_similarity_threshold is not None:
        params["text_similarity_threshold"] = float(text_similarity_threshold)

    display_name = custom_name.strip() if custom_name and custom_name.strip() else model_name
    model_id = uuid.uuid4().hex[:12]

    model_cfg = ModelConfig(
        id=model_id,
        name=display_name,
        provider=provider,
        params=params,
    )
    cfg.models[model_id] = model_cfg
    ctx.save()
    state.invalidate_tts()

    return _models_table(cfg), f"Model '{display_name}' added."


def delete_model(
    state: AppState, model_id: str, session: Optional[SessionContext] = None,
) -> tuple[list[list[str]], str]:
    """Delete a model config by ID."""
    ctx = session or state
    cfg = ctx.config

    if not model_id or model_id not in cfg.models:
        return _models_table(cfg), "Select a model to delete."

    model_cfg = cfg.models.pop(model_id)

    # Remove associated phonetic mappings
    keys_to_remove = [k for k in cfg.phonetic_mappings if k.endswith(f"::{model_id}")]
    for k in keys_to_remove:
        del cfg.phonetic_mappings[k]

    # Remove associated voice+model params
    keys_to_remove = [k for k in cfg.model_voice_params if k.endswith(f"::{model_id}")]
    for k in keys_to_remove:
        del cfg.model_voice_params[k]

    ctx.save()
    state.invalidate_tts()
    return _models_table(cfg), f"Deleted model '{model_cfg.name}'."


def load_model_for_edit(
    state: AppState, model_id: str,
    config: Optional[AppConfig] = None,
) -> tuple[str, int, float, float]:
    """
    Load a saved model's current values into the edit form.

    Returns:
        (name, max_iterations, accent_drift_threshold, text_similarity_threshold)
    """
    cfg = config or state.config

    if not model_id or model_id not in cfg.models:
        return "", 10, 0.17, 0.85

    model_cfg = cfg.models[model_id]
    return (
        model_cfg.name,
        model_cfg.params.get("max_iterations", 10),
        model_cfg.params.get("accent_drift_threshold", 0.17),
        model_cfg.params.get("text_similarity_threshold", 0.85),
    )


def edit_model(
    state: AppState,
    model_id: str,
    new_name: Optional[str],
    max_iterations: Optional[int],
    accent_drift_threshold: Optional[float],
    text_similarity_threshold: Optional[float],
    session: Optional[SessionContext] = None,
) -> tuple[list[list[str]], str]:
    """
    Update an existing saved model's name and parameters.

    Returns:
        (updated_models_table, status_message)
    """
    ctx = session or state
    cfg = ctx.config

    if not model_id or model_id not in cfg.models:
        return _models_table(cfg), "Select a model to edit."

    model_cfg = cfg.models[model_id]

    if new_name and new_name.strip():
        model_cfg.name = new_name.strip()

    if max_iterations is not None and max_iterations > 0:
        model_cfg.params["max_iterations"] = int(max_iterations)
    if accent_drift_threshold is not None:
        model_cfg.params["accent_drift_threshold"] = float(accent_drift_threshold)
    if text_similarity_threshold is not None:
        model_cfg.params["text_similarity_threshold"] = float(text_similarity_threshold)

    ctx.save()
    state.invalidate_tts()

    return _models_table(cfg), f"Model '{model_cfg.name}' updated."


def download_model(provider: str, model_name: str) -> tuple[str, dict]:
    """Download a HuggingFace model to the local cache.

    Returns:
        (status_message, download_button_update)
    """
    import gradio as gr

    defaults = get_provider_model_defaults(provider, model_name)
    model_path = defaults.get("model_path")
    if not model_path:
        return "No download needed.", gr.Button(visible=False)
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(model_path)
        return "Downloaded", gr.Button(visible=False)
    except Exception as e:
        return f"Download failed: {e}", gr.Button(visible=True)


def _models_table(config: AppConfig) -> list[list[str]]:
    """Build the models table data for Gradio Dataframe."""
    return [
        [m.name, m.provider, str(m.params)]
        for m in config.models.values()
    ]


# ---------------------------------------------------------------------------
# Dropdown helpers
# ---------------------------------------------------------------------------

def _voice_display_label(v: VoiceProfile) -> str:
    """Build a display label for a voice, appending its description if present."""
    if v.description:
        return f"{v.name} — {v.description}"
    return v.name


def voice_choices(config: AppConfig) -> list[tuple[str, str]]:
    """Return (display_label, value) pairs for voice dropdown.

    Built-in voices appear first, followed by user-created voices.
    """
    builtin = [(_voice_display_label(v), v.id) for v in BUILTIN_VOICES]
    user = [(_voice_display_label(v), v.id) for v in config.voices.values()]
    return builtin + user


def user_voice_choices(config: AppConfig) -> list[tuple[str, str]]:
    """Return (display_label, value) pairs for user-created voices only."""
    return [(_voice_display_label(v), v.id) for v in config.voices.values()]


def _is_custom_voice_model(model_cfg: ModelConfig) -> bool:
    """Check whether a model config refers to a Qwen CustomVoice model."""
    model_path = model_cfg.params.get("model_path", "")
    return "CustomVoice" in model_path


def status_for_model_voice(
    config: AppConfig, model_id: Optional[str], voice_choices: list
) -> str:
    """Return a proactive status message when no compatible voices exist."""
    if not model_id or voice_choices:
        return ""
    model_cfg = config.models.get(model_id)
    if model_cfg is None:
        return ""
    if model_cfg.provider == "breeze" and model_cfg.params.get("adapter_path"):
        if _adapter_profile_id(model_cfg) is None:
            return "Restore the registered Breeze adapter files or select another model."
        return "Restore the registered Breeze adapter's source voice or select another model."
    if model_cfg.provider == "qwen" and not _is_custom_voice_model(model_cfg):
        return (
            "This Qwen Base model requires voice cloning — add a custom voice "
            "with reference audio in the Voices tab, or switch to a CustomVoice model."
        )
    if model_cfg.provider == "qwen" and _is_custom_voice_model(model_cfg):
        return (
            "This CustomVoice model requires a built-in speaker voice (e.g. Vivian, Ryan). "
            "Voice cloning with reference audio is only supported on Base models."
        )
    return ""


def _adapter_profile_id(model_cfg: ModelConfig) -> Optional[str]:
    from ..finetuning.storage import read

    try:
        adapter = Path(model_cfg.params["adapter_path"])
        profile_id = read(adapter / "model_manifest.json")["speaker_profile_id"]
        if isinstance(profile_id, str) and (adapter / "adapter.safetensors").is_file():
            return profile_id
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("Cannot read Breeze adapter registration for model %s", model_cfg.id)
    return None


def voice_choices_for_model(
    config: AppConfig, model_id: Optional[str]
) -> list[tuple[str, str]]:
    """Return voice choices filtered by the selected model's provider.

    Built-in voices are filtered to only those matching the model's
    provider.  For Qwen Base models, built-in speaker voices are hidden
    (they require a CustomVoice model).  For Qwen CustomVoice models,
    user-created voice-cloning voices are hidden (they require a Base
    model).
    """
    if not model_id:
        return []

    model_cfg = config.models.get(model_id)
    if model_cfg is None:
        return []

    if model_cfg.provider == "breeze" and model_cfg.params.get("adapter_path"):
        profile = config.voices.get(_adapter_profile_id(model_cfg))
        if profile and profile.reference_audio and profile.reference_text:
            return [(_voice_display_label(profile), profile.id)]
        return []

    provider = model_cfg.provider
    is_custom = provider == "qwen" and _is_custom_voice_model(model_cfg)
    is_qwen_base = provider == "qwen" and not is_custom

    # Qwen Base models only support voice cloning via reference audio,
    # so hide built-in named-speaker voices (they have no reference audio).
    if is_qwen_base:
        builtin = []
    else:
        builtin = [(_voice_display_label(v), v.id) for v in BUILTIN_VOICES if v.provider == provider]

    # Qwen CustomVoice models only support named speakers, so hide
    # user-created voices that rely on reference audio (voice cloning).
    if is_custom:
        user = [(_voice_display_label(v), v.id) for v in config.voices.values() if v.speaker]
    else:
        user = [(_voice_display_label(v), v.id) for v in config.voices.values()]

    return builtin + user


def model_choices(config: AppConfig) -> list[tuple[str, str]]:
    """Return (display_label, value) pairs for model dropdown."""
    return [(m.name, m.id) for m in config.models.values()]


# ---------------------------------------------------------------------------
# Library tab
# ---------------------------------------------------------------------------


def library_table(
    state: AppState,
    model_filter: Optional[str] = None,
    voice_filter: Optional[str] = None,
    text_search: Optional[str] = None,
    session: Optional[SessionContext] = None,
) -> list[list]:
    """Build filtered library table rows, sorted newest-first.

    Each row: [Timestamp, Model, Voice, Text (truncated), Duration, Status, ID (hidden)]
    """
    records = session.history if session else state.history
    if model_filter:
        records = [r for r in records if r.model_name == model_filter]
    if voice_filter:
        records = [r for r in records if r.voice_name == voice_filter]
    if text_search and text_search.strip():
        query = text_search.strip().lower()
        records = [r for r in records if query in r.text.lower()]

    records = sorted(records, key=lambda r: r.timestamp, reverse=True)

    rows = []
    for r in records:
        ts = datetime.fromtimestamp(r.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        text_preview = r.text[:80] + "..." if len(r.text) > 80 else r.text
        dur = f"{r.duration_sec:.1f}s" if r.duration_sec else ""
        status = "OK" if os.path.exists(r.audio_path) else "File missing"
        rows.append([ts, r.model_name, r.voice_name, text_preview, dur, status, r.id])
    return rows


def library_model_choices(
    state: AppState, session: Optional[SessionContext] = None,
) -> list[str]:
    """Return distinct model names from history for the filter dropdown."""
    records = session.history if session else state.history
    names = sorted({r.model_name for r in records})
    return names


def library_voice_choices(
    state: AppState, session: Optional[SessionContext] = None,
) -> list[str]:
    """Return distinct voice names from history for the filter dropdown."""
    records = session.history if session else state.history
    names = sorted({r.voice_name for r in records if r.voice_name})
    return names


def library_get_audio(
    state: AppState, record_id: str,
    session: Optional[SessionContext] = None,
) -> tuple[Optional[str], str]:
    """Look up a record by ID and return (audio_path_or_None, full_text)."""
    records = session.history if session else state.history
    for r in records:
        if r.id == record_id:
            path = r.audio_path if os.path.exists(r.audio_path) else None
            return path, r.text
    return None, ""


def library_get_record(
    state: AppState, record_id: str,
    session: Optional[SessionContext] = None,
) -> Optional[GenerationRecord]:
    """Look up a full GenerationRecord by ID."""
    records = session.history if session else state.history
    for r in records:
        if r.id == record_id:
            return r
    return None


def library_delete_record(
    state: AppState, record_id: str,
    session: Optional[SessionContext] = None,
) -> str:
    """Delete a single library record (audio file is left untouched)."""
    if session:
        if session.delete_generation_record(record_id):
            return "Record deleted."
        return "Record not found."
    if state.delete_generation_record(record_id):
        return "Record deleted."
    return "Record not found."


def library_clear_history(
    state: AppState, session: Optional[SessionContext] = None,
) -> str:
    """Clear all library history."""
    count = session.clear_history() if session else state.clear_history()
    return f"Cleared {count} record(s)."


# ---------------------------------------------------------------------------
# Training tab
# ---------------------------------------------------------------------------


def train_classifier(
    state: AppState,
    voice_id: str,
    dataset_dir: str,
):
    """
    Generator that runs classifier training in a background thread,
    streaming log lines to the UI via yield.

    The trained model is saved to ~/.rho_tts/models/{voice_id}_classifier.pkl.

    Yields:
        (log_text, status_message)
    """
    from ..validation.classifier import get_model_path
    from ..validation.classifier.trainer import train

    if not voice_id:
        yield "", "Error: Please select a voice."
        return
    if not dataset_dir or not dataset_dir.strip():
        yield "", "Error: Dataset directory is required."
        return

    dataset_dir = dataset_dir.strip()

    q = queue.Queue()
    log_lines = []

    def on_progress(msg: str):
        q.put(("log", msg))

    def run():
        try:
            train(dataset_dir, voice_id=voice_id, progress_callback=on_progress)
            saved_path = get_model_path(voice_id)
            q.put(("done", f"Training complete! Model saved to {saved_path}"))
        except FileNotFoundError as e:
            q.put(("error", str(e)))
        except Exception as e:
            q.put(("error", f"Training failed: {e}"))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    while True:
        kind, msg = q.get()
        if kind == "log":
            log_lines.append(msg)
            # Show live progress in status bar; fall back to generic message
            if msg.startswith("Extracting:"):
                status = msg.split(" — ")[0]   # e.g. "Extracting: 182/1822 (10%)"
            else:
                status = "Training..."
            yield "\n".join(log_lines), status
        elif kind in ("done", "error"):
            log_lines.append(msg)
            yield "\n".join(log_lines), msg
            break
