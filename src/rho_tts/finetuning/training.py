"""Launch the pinned trainer with its own interpreter and cache."""

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .storage import (
    BASE,
    NEUTRAL,
    TRAINER,
    digest,
    inside,
    lock,
    read,
    rows,
    transaction,
    verify_bundle,
    write,
    write_rows,
)

PATCH = Path(__file__).with_name("voice_direction.patch")


@dataclass(frozen=True)
class TrainConfig:
    trainer: Path
    python: Path
    model: Path
    rank: int = 8
    steps: int = 100
    save_every: int = 10
    seed: int = 42
    probe_steps: int = 30
    minimum_gap: float = 0.001


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def prepare(source, destination):
    """Create a private clean patched clone. Leave the supplied checkout untouched."""
    with transaction(destination) as tmp:
        subprocess.run(["git", "clone", "--no-local", str(source), str(tmp)], check=True)
        git(tmp, "checkout", "--detach", TRAINER)
        git(tmp, "apply", str(PATCH))
        git(tmp, "add", "training", "models/breeze.py", "breeze_infer/templates.py")
        git(
            tmp,
            "-c",
            "user.name=rho-tts",
            "-c",
            "user.email=local@localhost",
            "commit",
            "--no-gpg-sign",
            "-m",
            "Add target-only Voice Direction supervision",
        )


def run_process(command, cwd, cancel=None, training=False):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.Popen(list(map(str, command)), cwd=cwd, env=env)
    try:
        while proc.poll() is None:
            if cancel and cancel.exists():
                proc.terminate()
                proc.wait()
                raise InterruptedError("Cancelled at trainer boundary" if training else "Cancelled")
            time.sleep(0.25)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


def export_rows(dataset, out, arm):
    manifest = verify_bundle(dataset)
    for split in ("train", "val"):
        records = []
        for item in rows(dataset / f"{split}.jsonl"):
            paths = [item[k] for k in ("audio_path", "reference_audio_path", "reference_text_path")]
            if any(path not in manifest["files"] for path in paths):
                raise ValueError("Unbound trainer input")
            audio, ref, transcript = [inside(dataset, path) for path in paths]
            row = dict(audio=str(audio), text=item["text"])
            if arm != "feasibility":
                row.update(
                    reference_audio=str(ref),
                    reference_text=transcript.read_bytes().decode("utf-8"),
                    instruction=NEUTRAL if arm == "B" else item["instruction"],
                    teacher_instruction=item["instruction"],
                )
            records.append(row)
        write_rows(out / f"{split}.jsonl", records)


def resume_checkpoint(fit):
    # The trainer refuses to overwrite a partial checkpoint after an interrupted save.
    partials = list(fit.glob("checkpoint-step-*.partial"))
    if partials:
        interrupted = Path(tempfile.mkdtemp(prefix="interrupted-checkpoints-", dir=fit))
        for partial in partials:
            partial.rename(interrupted / partial.name)
    checkpoints = sorted(fit.glob("checkpoint-step-*/checkpoint-receipt.json"))
    return checkpoints[-1].parent if checkpoints else None


def train(dataset, run_root, config, feasibility=False, cancel=None):
    dataset, run_root = Path(dataset).resolve(), Path(run_root).resolve()
    manifest = verify_bundle(dataset)
    if config.steps < 1 or config.save_every < 1 or config.steps % config.save_every:
        raise ValueError("Save interval must divide the positive training step count")
    model = config.model.resolve()
    if model.name != BASE and not (
        (model / "BASE_MODEL_REVISION").is_file() and (model / "BASE_MODEL_REVISION").read_text().strip() == BASE
    ):
        raise ValueError("Supply the pinned model snapshot")
    if not config.python.is_absolute():
        raise ValueError("Specify the absolute trainer Python executable")
    run_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with lock(run_root):
        if not feasibility:
            protocol = read(run_root.parent / "protocol/protocol.json")
            if protocol["dataset_sha256"] != digest(dataset / "dataset_manifest.json"):
                raise ValueError("Protocol belongs to another dataset")
        repo = run_root / "trainer"
        if not repo.exists():
            prepare(config.trainer.resolve(), repo)
        if git(repo, "rev-parse", "HEAD^") != TRAINER or git(repo, "status", "--porcelain"):
            raise ValueError("Unexpected trainer checkout")
        # Compare the exact patched source, including on resume.
        subprocess.run(["git", "apply", "--reverse", "--check", str(PATCH)], cwd=repo, check=True)
        run_id = dict(
            dataset=digest(dataset / "dataset_manifest.json"),
            patch=digest(PATCH),
            config={k: str(v) for k, v in asdict(config).items()},
            feasibility=feasibility,
        )
        if not feasibility:
            run_id["protocol"] = digest(run_root.parent / "protocol/protocol.json")
        receipt = run_root / "inputs.json"
        if receipt.exists() and read(receipt) != run_id:
            raise ValueError("Training inputs changed; use a new run directory")
        write(receipt, run_id)
        for arm in ("feasibility",) if feasibility else ("B", "C"):
            out = run_root / arm
            out.mkdir(exist_ok=True)
            if (out / "model").exists():
                meta = read(out / "model/model_manifest.json")
                if meta["dataset_sha256"] != run_id["dataset"] or meta["adapter_sha256"] != digest(
                    out / "model/adapter.safetensors"
                ):
                    raise ValueError("Completed training artifact changed")
                continue
            export_rows(dataset, out, arm)
            cache = out / "cache"

            def launch(module, *args):
                run_process([config.python, "-m", module, *args], repo, cancel, module == "training.real_lora")

            if (out / "prepared/cache").is_dir() and not cache.exists():
                (out / "prepared/cache").rename(cache)
            if arm == "C":
                probe = out / "probe.json"
                if not probe.exists():
                    records = rows(out / "train.jsonl")
                    pair = next(
                        (
                            [a, b]
                            for i, a in enumerate(records)
                            for b in records[i + 1 :]
                            if a["text"] == b["text"] and a["instruction"] != b["instruction"]
                        ),
                        None,
                    )
                    if not pair or not config.minimum_gap > 0 or config.probe_steps < 1:
                        raise ValueError(
                            "Paired probe needs two reviewed styles of the same training text and a positive margin"
                        )
                    write(out / "pair.json", pair)
                    launch(
                        "training.rho_probe",
                        "--model",
                        model,
                        "--examples",
                        out / "pair.json",
                        "--output",
                        probe,
                        "--steps",
                        config.probe_steps,
                        "--minimum-gap",
                        config.minimum_gap,
                        "--seed",
                        config.seed,
                    )
                if read(probe)["passed"] is not True:
                    raise ValueError("Counterfactual learning gate failed")
            if not cache.exists():
                # Upstream leaves a partial cache on SIGTERM. Isolate each attempt.
                with transaction(out / "prepared") as staging:
                    launch(
                        "training.real_data",
                        "--model-root",
                        model,
                        "--train-manifest",
                        out / "train.jsonl",
                        "--validation-manifest",
                        out / "val.jsonl",
                        "--output-root",
                        staging / "cache",
                        "--train-limit",
                        len(rows(out / "train.jsonl")),
                        "--validation-limit",
                        len(rows(out / "val.jsonl")),
                    )
                (out / "prepared/cache").rename(cache)
            fit = out / "fit"
            if not (fit / "training-receipt.json").exists():
                checkpoint = resume_checkpoint(fit)
                resume = ["--resume-checkpoint", checkpoint] if checkpoint else []
                launch(
                    "training.real_lora",
                    "--model-root",
                    model,
                    "--cache-root",
                    cache,
                    "--output-root",
                    fit,
                    "--validation-examples",
                    len(rows(out / "val.jsonl")),
                    "--rank",
                    config.rank,
                    "--alpha",
                    2 * config.rank,
                    "--seed",
                    config.seed,
                    "--max-steps",
                    config.steps,
                    "--save-every",
                    config.save_every,
                    "--warmup-steps",
                    0,
                    "--gradient-accumulation",
                    1,
                    *resume,
                )
            launch("training.select_checkpoint", "--training-root", fit)
            chosen = Path(read(fit / "selected-checkpoint.json")["selected"]["checkpoint"])
            receipt_data = read(chosen / "checkpoint-receipt.json")
            checkpoint = chosen / "adapter.safetensors"
            sha = digest(checkpoint)
            if sha != receipt_data["roles"][checkpoint.name]:
                raise ValueError("Checkpoint hash mismatch")
            training = read(fit / "training-receipt.json")
            item = rows(dataset / "train.jsonl")[0]
            with transaction(out / "model") as tmp:
                shutil.copyfile(checkpoint, tmp / checkpoint.name)
                write(
                    tmp / "model_manifest.json",
                    dict(
                        schema_version=1,
                        base_revision=BASE,
                        adapter_sha256=sha,
                        reference_sha256=item["reference_audio_sha256"],
                        reference_text_sha256=item["reference_text_sha256"],
                        speaker_profile_id=manifest["voice_id"],
                        consent_record=manifest["consent_record"],
                        dataset_sha256=run_id["dataset"],
                        rank=config.rank,
                        alpha=config.rank * 2,
                        target_modules=list(training["target_families"]),
                        arm=arm,
                        checkpoint=chosen.name,
                        trainer_revision=git(repo, "rev-parse", "HEAD"),
                    ),
                )


def verify_training_protocol(root):
    inputs = read(root / "runs/inputs.json")
    if inputs["protocol"] != digest(root / "protocol/protocol.json"):
        raise ValueError("Protocol differs from the pre-training registration")


def feasibility_spike(config, train_manifest, validation_manifest, text, output, consent_record):
    """Exercise vanilla LoRA, checkpoint/resume, merge and fresh unseen-text speech."""
    from .planner import words

    if not consent_record.strip() or not words(text):
        raise ValueError("Consent record and unseen synthesis text are required")
    repo, model, out = config.trainer.resolve(), config.model.resolve(), output.resolve()
    if git(repo, "rev-parse", "HEAD") != TRAINER or git(repo, "status", "--porcelain"):
        raise ValueError("Feasibility requires a clean checkout of the pinned trainer")
    if model.name != BASE:
        raise ValueError("Use the pinned base snapshot")
    clips = set()
    transcripts = {words(text)}
    selected = []
    for manifest in (train_manifest, validation_manifest):
        items = rows(manifest)
        if not items:
            raise ValueError("Both manifests require a consented example")
        row = items[0]
        audio = Path(row["audio"]).resolve(strict=True)
        checksum = digest(audio)
        if not words(row["text"]) or words(row["text"]) in transcripts or checksum in clips:
            raise ValueError("Supply disjoint train, validation and inference examples")
        selected.append(dict(text=row["text"], audio=str(audio)))
        clips.add(checksum)
        transcripts.add(words(row["text"]))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    write(
        out / "provenance.json",
        dict(consent_record=consent_record, base=BASE, trainer=TRAINER, audio_hashes=sorted(clips)),
    )
    for split, row in zip(("train", "val"), selected):
        write_rows(out / f"{split}.jsonl", [row])

    def launch(module, *args):
        run_process([config.python, "-m", module, *args], repo)

    cache, fit = out / "cache", out / "fit"
    launch(
        "training.real_data",
        "--model-root",
        model,
        "--train-manifest",
        out / "train.jsonl",
        "--validation-manifest",
        out / "val.jsonl",
        "--output-root",
        cache,
        "--train-limit",
        1,
        "--validation-limit",
        1,
    )
    args = [
        "--model-root",
        model,
        "--cache-root",
        cache,
        "--output-root",
        fit,
        "--validation-examples",
        1,
        "--max-steps",
        2,
        "--save-every",
        1,
        "--gradient-accumulation",
        1,
        "--warmup-steps",
        0,
    ]
    try:
        launch("training.real_lora", *args, "--stop-after-step", 1)
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 75:
            raise
    else:
        raise RuntimeError("Trainer did not stop at the requested checkpoint")
    launch("training.real_lora", *args, "--resume-checkpoint", fit / "checkpoint-step-000001")
    launch(
        "training.real_lora_verify",
        "--model-root",
        model,
        "--cache-root",
        cache,
        "--training-root",
        fit,
        "--merged-output",
        out / "merged",
        "--validation-examples",
        1,
    )
    launch(
        "infer",
        out / "merged",
        "--text",
        text,
        "--ref-audio",
        selected[0]["audio"],
        "--ref-text",
        selected[0]["text"],
        "--output",
        out / "unseen.wav",
    )
    import wave

    with wave.open(str(out / "unseen.wav")) as wav:
        if not wav.getnframes() or wav.getnchannels() != 1 or wav.getframerate() != 24000:
            raise ValueError("Fresh-process synthesis produced invalid audio")
    write(
        out / "complete.json",
        dict(waveform_sha256=digest(out / "unseen.wav"), receipt=digest(fit / "verification-receipt.json")),
    )
