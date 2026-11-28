"""Apply a data-only Instavar adapter before building the inference runtime."""

import hashlib
import json
import math
from pathlib import Path

from .storage import digest


def apply(model, root, base_revision, reference_audio, reference_text):
    import torch
    from safetensors.torch import load

    root = Path(root)
    manifest = (root / "model_manifest.json").read_bytes()
    meta = json.loads(manifest)
    if meta["schema_version"] != 1 or meta["base_revision"] != base_revision:
        raise ValueError("Incompatible Breeze adapter revision")
    if not reference_audio or digest(reference_audio) != meta["reference_sha256"]:
        raise ValueError("Select the registered voice's original conditioning recording")
    # Older jobs written in Windows text mode may have stored CRLF for an LF transcript.
    transcripts = (reference_text, reference_text.replace("\n", "\r\n")) if reference_text else ()
    if not any(
        hashlib.sha256(text.encode("utf-8")).hexdigest() == meta["reference_text_sha256"] for text in transcripts
    ):
        raise ValueError("The adapter requires the registered reference transcript")
    weights = (root / "adapter.safetensors").read_bytes()
    checksum = hashlib.sha256(weights).hexdigest()
    if checksum != meta["adapter_sha256"]:
        raise ValueError("Adapter checksum mismatch")
    rank, alpha = meta["rank"], meta["alpha"]
    if rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid LoRA configuration")
    tensors = load(weights)
    names = meta["target_modules"]
    if not names or set(tensors) != {f"{n}.lora_{side}" for n in names for side in ("A", "B")}:
        raise ValueError("Incomplete adapter target modules")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate adapter module")
    # Breeze merges these small CPU matrices before moving the model to CUDA.
    # The default host-wide pool can spend more time coordinating than merging.
    threads = torch.get_num_threads()
    cpu_merge = next(model.parameters()).device.type == "cpu"
    cap_threads = cpu_merge and threads > 4
    if cap_threads:
        torch.set_num_threads(4)
    try:
        with torch.no_grad():
            for name in names:
                layer = model.get_submodule(name)
                a, b = tensors[name + ".lora_A"], tensors[name + ".lora_B"]
                if (
                    not isinstance(layer, torch.nn.Linear)
                    or a.shape != (rank, layer.in_features)
                    or b.shape != (layer.out_features, rank)
                ):
                    raise ValueError(f"Adapter shape mismatch in {name}")
                delta = b.to(layer.weight) @ a.to(layer.weight)
                layer.weight.add_(delta, alpha=alpha / rank)
    finally:
        if cap_threads:
            torch.set_num_threads(threads)
    return checksum, hashlib.sha256(manifest).hexdigest()
