"""Versioned job files and atomic local transactions."""

import errno
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

BASE = "ee9fc7cf3ea481e1b1cb3a0aef13038efbb68fb5"
TRAINER = "7d87c54fbf346cfe31d9786aad5a2918e08f1c7d"
ROOT = Path.home() / ".rho_tts" / "finetuning"
NEUTRAL = "Speak clearly and naturally."
REQUIRED_CHECKS = ("speaker_passed", "stt_passed", "accent_passed", "audio_passed")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inside(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid relative path {relative}")
    resolved = (root / path).resolve()
    resolved.relative_to(root.resolve())
    return resolved


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        try:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
        except BaseException:
            os.unlink(f.name)
            raise
    os.replace(f.name, path)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path, records):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in records))


@contextmanager
def transaction(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    temporary = Path(tempfile.mkdtemp(dir=dest.parent, prefix="." + dest.name))
    try:
        yield temporary
        temporary.rename(dest)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


@contextmanager
def lock(root, *, blocking=True):
    # Closing the handle releases the OS lock even if the job process exits.
    with (root / ".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                if not blocking and exc.errno in (errno.EACCES, errno.EAGAIN):
                    raise BlockingIOError from exc
                raise
        else:
            import fcntl

            flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(handle, flags)
        yield


def verify_bundle(root):
    manifest = read(root / "dataset_manifest.json")
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported dataset version")
    for relative, checksum in manifest["files"].items():
        if digest(inside(root, relative)) != checksum:
            raise ValueError(f"Dataset hash mismatch for {relative}")
    from .planner import near, words

    inventory = manifest["files"]
    if not manifest.get("consent_record", "").strip():
        raise ValueError("Missing source consent")
    seen_audio, seen_ids, texts = set(), set(), {}
    for split in ("train", "val", "test"):
        name = f"{split}.jsonl"
        if name not in inventory:
            raise ValueError(f"Missing split inventory for {split}")
        items = rows(root / name)
        if not items:
            raise ValueError(f"Empty {split} split")
        for row in items:
            qc = row["qc"]
            if (
                row["schema_version"] != 1
                or row["split"] != split
                or row["teacher_revision"] != BASE
                or qc["style_review"] != "accepted"
                or any(
                    qc[key] is not True
                    for key in ("accepted", *REQUIRED_CHECKS)
                )
            ):
                raise ValueError("Invalid frozen training row")
            for path_key, hash_key in (
                ("audio_path", "audio_sha256"),
                ("reference_audio_path", "reference_audio_sha256"),
                ("reference_text_path", "reference_text_sha256"),
            ):
                if inventory.get(row[path_key]) != row[hash_key]:
                    raise ValueError("Unverified training artifact")
            if any(row[k] not in inventory for k in ("generation_manifest_path", "acceptance_evidence_path")):
                raise ValueError("Missing generation evidence")
            if any(row.get(stage, {}).get("status") == "applied" for stage in ("noise_cleanup", "loudness_leveling")):
                raw_hash = row["raw_audio_sha256"]
                acceptance = read(inside(root, row["acceptance_evidence_path"]))
                if (
                    inventory.get(row["raw_audio_path"]) != raw_hash
                    or acceptance["audio_sha256"] != raw_hash
                    or acceptance["review"]["audio_sha256"] != raw_hash
                ):
                    raise ValueError("Processing provenance does not match the reviewed audio")
                processed = acceptance.get("processed_audio")
                if processed is not None and (
                    processed["audio_sha256"] != row["audio_sha256"]
                    or any(processed[key] is not True for key in REQUIRED_CHECKS)
                ):
                    raise ValueError("Processed audio does not match its passing checks")
            if row["audio_sha256"] in seen_audio or row["sample_id"] in seen_ids:
                raise ValueError("Duplicate training sample")
            seen_audio.add(row["audio_sha256"])
            seen_ids.add(row["sample_id"])
            norm = words(row["text"])
            if norm not in texts:
                if any(other_split != split and near(norm, other) for other, other_split in texts.items()):
                    raise ValueError("Near-duplicate across splits")
                texts[norm] = split
            elif texts[norm] != split:
                raise ValueError("Transcript crosses split boundary")
    return manifest
