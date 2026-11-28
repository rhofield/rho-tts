"""Local Studio workflow for Breeze adaptation."""

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

from ..finetuning import BreezeFineTuneJob, DatasetPlan, TrainConfig
from ..finetuning.evaluation import identity, protocol, score
from ..finetuning.planner import DEFAULT_STYLES, PILOT_TEXT, STYLES, plan
from ..finetuning.quality import repeated_take, waveform_signature
from ..finetuning.storage import BASE, ROOT, TRAINER, digest, inside, lock, read, transaction
from .config import ModelConfig

PROTOCOL_DEFAULTS = dict(
    primary="adherence",
    improvement=0.25,
    wer_margin=0.02,
    naturalness_margin=0.25,
    adherence_margin=0.1,
    minimum_similarity=0.75,
    minimum_listeners=3,
    minimum_texts=10,
    seeds=[1701, 1702],
)
SPLITS = {"train": "training", "val": "validation", "test": "test"}
CHECKS = {
    "speaker_passed": "Speaker similarity",
    "stt_passed": "Transcript match",
    "accent_passed": "Accent drift",
    "audio_passed": "Audio signal",
}
ACTIVE_STAGES = {"generating", "training", "trial_training", "evaluating"}


def add_registered_model(config, job, path):
    model = ModelConfig(
        id=path.name,
        name=config.voices[job.config["voice_id"]].name + " (Breeze LoRA)",
        provider="breeze",
        params=dict(adapter_path=str(path), cfg_scale=4.0),
    )
    config.models[model.id] = model
    return model


def planned_summary(rows):
    distinct = {split: len({r["text"] for r in rows if r["split"] == split}) for split in SPLITS}
    sizes = ", ".join(f"{count} {SPLITS[split]}" for split, count in distinct.items())
    scales = {row["style_group"]: row["cfg_scale"] for row in rows}
    guidance = ", ".join(f"{style} {cfg:g}" for style, cfg in scales.items())
    summary = f"**{len(rows)} clips planned** across {sizes} sentences. Guidance: {guidance}."
    if distinct["test"] < 2:
        summary += (
            " This batch supports a training preview. Add distinct sentences above until the plan has at least "
            "two test sentences for scored evaluation."
        )
    if not set(DEFAULT_STYLES) <= scales.keys():
        summary += " Scored evaluation requires all six default deliveries."
    return summary


def batch_state(job):
    rows = job.planned()
    candidates = []
    for row in rows:
        folder = job.root / "candidates" / row["sample_id"]
        path = folder / "acceptance.json"
        if path.exists():
            review = folder / "review.json"
            candidates.append((row, folder, read(path), read(review) if review.exists() else None))
    return read(job.root / "job_state.json"), rows, candidates


def batch_stage(job, stage):
    if stage in ACTIVE_STAGES:
        try:
            with lock(job.root, blocking=False):
                # Re-read under the lock in case the operation just completed.
                stage = read(job.root / "job_state.json")["stage"]
                return "interrupted" if stage in ACTIVE_STAGES else stage
        except BlockingIOError:
            pass
    return stage


def review_totals(candidates, *, check_duplicates=False):
    counts, splits = Counter(), Counter()
    seconds = 0
    signatures, hashes = [], set()
    for row, folder, evidence, review in candidates:
        if not evidence["eligible"]:
            counts["failed"] += 1
        elif review is None:
            counts["pending"] += 1
        elif review["accepted"]:
            counts["accepted"] += 1
            if check_duplicates:
                checksum = evidence["audio_sha256"]
                if checksum in hashes:
                    continue
                signature = waveform_signature(folder / "sample.wav")
                if repeated_take(signature, signatures):
                    continue
                signatures.append(signature)
                hashes.add(checksum)
            splits[row["split"]] += 1
            seconds += evidence["seconds"]
        else:
            counts["rejected"] += 1
    return counts, splits, seconds


def evaluation_blocker(rows, minimum_texts):
    test = [row for row in rows if row["split"] == "test"]
    count = len({row["text"] for row in test})
    if count < minimum_texts:
        return f"This batch has {count} distinct test sentences. Scored evaluation requires {minimum_texts}."
    if not set(DEFAULT_STYLES) <= {row["style_group"] for row in test}:
        return "Choose all six default deliveries for scored evaluation."
    return ""


def training_blocker(dataset):
    directions = {}
    for line in (dataset / "train.jsonl").read_text().splitlines():
        row = json.loads(line)
        directions.setdefault(row["text"], set()).add(row["instruction"])
    if not any(len(values) > 1 for values in directions.values()):
        return "Matched training needs two accepted deliveries of the same training sentence."
    return ""


def rating_coverage(pack, files, minimum):
    """Check coverage using the same complete-listener rule as the scorer."""
    with (pack / "ratings.csv").open(newline="") as stream:
        expected = {row["clip"]: (row["text"], row["instruction"]) for row in csv.DictReader(stream)}
    listeners = {}
    for path in files:
        with Path(path).open(newline="") as stream:
            for row in csv.DictReader(stream):
                clip, listener = row["clip"], row["listener"].strip()
                if not listener or expected.get(clip) != (row["text"], row["instruction"]):
                    raise ValueError("Use the rating CSV from this listening pack and enter a listener ID.")
                seen = listeners.setdefault(listener, set())
                if clip in seen:
                    raise ValueError("A listener has more than one rating for the same clip.")
                seen.add(clip)
                if not all(1 <= float(row[field]) <= 5 for field in ("adherence", "naturalness")):
                    raise ValueError("Enter adherence and naturalness ratings from 1 to 5.")
    complete = sum(len(seen) == len(expected) for seen in listeners.values())
    if complete < minimum:
        raise ValueError(f"{complete} of {minimum} required listeners have rated every clip.")


def training_defaults():
    home = Path.home()
    local = home / ".rho_tts"
    trainers = (
        local / "repos/breeze-tts2-finetuning",
        Path.cwd() / "breeze-tts2-finetuning",
        Path(tempfile.gettempdir()) / "rho-3060-trainer",
    )
    trainer = next((p for p in trainers if (p / "training/real_lora.py").is_file()), "")
    envs = (local / "venvs/breeze-training", local / "venvs/breeze")
    python = next(
        (p for env in envs for p in (env / "bin/python", env / "Scripts/python.exe") if p.is_file()),
        sys.executable,
    )
    from huggingface_hub import constants

    model = Path(constants.HF_HUB_CACHE) / "models--BreezeBlue--Breeze-TTS-2" / "snapshots" / BASE
    return str(trainer), str(python), str(model) if (model / "config.json").is_file() else ""


def training_paths(repo, python, model):
    trainer, interpreter, snapshot = (Path(p).expanduser() for p in (repo, python, model))
    if not (trainer / "training/real_lora.py").is_file():
        raise ValueError("Choose a checkout of the Breeze fine-tuning trainer.")
    head = subprocess.run(
        ["git", "-C", str(trainer), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if head.returncode or head.stdout.strip() != TRAINER:
        raise ValueError(f"Check out the pinned trainer revision {TRAINER[:8]}.")
    if not interpreter.is_absolute() or not interpreter.is_file():
        raise ValueError("Choose the absolute path to the training Python executable.")
    check = subprocess.run(
        [
            str(interpreter),
            "-c",
            "import importlib.util as u; assert all(u.find_spec(p) "
            "for p in ('torch','torchaudio','transformers','soundfile','qwen_tts'))",
        ],
        capture_output=True,
        timeout=10,
    )
    if check.returncode:
        raise ValueError("The selected Python is missing Breeze training dependencies.")
    if snapshot.name != BASE or not (snapshot / "config.json").is_file():
        raise ValueError(f"Choose the downloaded Breeze snapshot ending in {BASE[:8]}…")
    return trainer, interpreter, snapshot


def build(state, tabs=None, generate_model=None, generate_voice=None, model_choices=None, voice_choices=None):
    import gradio as gr

    def guarded(fn):
        def run(*args):
            try:
                return fn(*args)
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                raise gr.Error(str(exc)) from exc

        return run

    def open_job(key):
        if not key:
            raise gr.Error("Select or create a batch first.")
        return BreezeFineTuneJob(inside(ROOT / "jobs", key))

    def voice_name(job):
        key = job.config["voice_id"]
        voice = state.config.voices.get(key)
        return voice.name if voice else key

    def batch_choices(selected=None):
        choices = []
        for path in sorted((ROOT / "jobs").glob("*/config.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            job = BreezeFineTuneJob(path.parent)
            pilot = path.parent / "pilot.json"
            label = f" · {read(pilot)['pilot']} follow-up" if pilot.exists() else ""
            choices.append((f"{voice_name(job)}{label} · {path.parent.name[:8]}", path.parent.name))
        ids = [key for _, key in choices]
        return gr.Dropdown(choices=choices, value=selected if selected in ids else next(iter(ids), None))

    def voices():
        return [(v.name, v.id) for v in state.config.voices.values() if v.reference_audio and v.reference_text]

    def make_plan(voice, consent, classifier, similarity, accent, texts, minutes, preset, styles, temperature, *scales):
        return DatasetPlan(
            voice,
            consent or "",
            (classifier or "").strip(),
            similarity,
            accent,
            minutes,
            expression_preset=preset,
            temperature=temperature,
            style_cfg={s: cfg for s, cfg in zip(STYLES, scales) if s in styles},
        ), (texts or "").splitlines()

    def plan_preview(*fields):
        spec, texts = make_plan(*fields)
        voice = state.config.voices.get(spec.voice_id)
        if voice is None:
            return "Choose a source voice to preview the batch."
        try:
            rows = list(
                plan(texts, voice.reference_text, expression_preset=spec.expression_preset, style_cfg=spec.style_cfg)
            )
        except ValueError as exc:
            return str(exc)
        missing = []
        if not spec.consent_record.strip():
            missing.append("speaker permission")
        if not spec.classifier or not Path(spec.classifier).expanduser().is_file():
            missing.append("calibrated classifier file")
        if not all(v is not None and 0 < v <= 1 for v in (spec.min_similarity, spec.accent_threshold)):
            missing.append("calibrated thresholds in (0, 1]")
        summary = planned_summary(rows)
        return summary + ("\n\nBefore creating: " + ", ".join(missing) + "." if missing else "")

    def create(*values):
        spec, texts = make_plan(*values)
        if not spec.classifier:
            raise ValueError(
                "Enter the calibrated accent classifier path in Advanced generation and calibration settings."
            )
        if (
            not spec.voice_id
            or any(v is None for v in (spec.min_similarity, spec.accent_threshold, spec.target_accepted_minutes))
        ):
            raise ValueError("Complete the source voice and required calibration settings.")
        spec = replace(spec, classifier=str(Path(spec.classifier).expanduser()))
        job = BreezeFineTuneJob.create(spec, texts, root=ROOT, config=state.config)
        return batch_choices(job.root.name), gr.Accordion(open=False)

    def reuse_settings(key):
        job = open_job(key)
        c = job.config
        rows = job.planned()
        selected = {row["style_group"]: row["cfg_scale"] for row in rows}
        return (
            c["voice_id"],
            c["consent_record"],
            c["classifier"],
            c["min_similarity"],
            c["accent_threshold"],
            "\n".join(dict.fromkeys(row["text"] for row in rows)),
            c["target_accepted_minutes"],
            c["expression_preset"],
            list(selected),
            c.get("temperature"),
            *[selected.get(s, 1 if s == "neutral" else 4) for s in STYLES],
            gr.Accordion(open=True),
        )

    def list_candidates(key, view):
        options = []
        if key:
            for row, _, info, review in batch_state(open_job(key))[2]:
                status = (
                    "Failed checks"
                    if not info["eligible"]
                    else ("Accepted" if review["accepted"] else "Rejected")
                    if review
                    else "Needs review"
                )
                if view in ("All clips", status) or (view == "Reviewed" and status in ("Accepted", "Rejected")):
                    options.append((f"{row['style_group'].capitalize()} · {row['text']} · {status}", row["sample_id"]))
        return gr.Dropdown(choices=options, value=options[0][1] if options else None)

    def show(key, sample):
        if not key or not sample:
            return None, "", "", "", "", "", "", gr.Button(interactive=False), gr.Button(interactive=False), None
        job = open_job(key)
        for row, folder, info, review in batch_state(job)[2]:
            if row["sample_id"] == sample:
                audio = (folder / "sample.wav").read_bytes()
                checksum = hashlib.sha256(audio).hexdigest()
                failures = [CHECKS.get(reason, reason) for reason in info["rejection_reasons"]]
                status = "Failed: " + ", ".join(failures) if failures else "Passed automated checks"
                if review:
                    status += " · " + ("Accepted" if review["accepted"] else "Rejected")
                can_review = (
                    info["eligible"] and checksum == info["audio_sha256"] and not (job.root / "dataset").exists()
                )
                return (
                    audio,
                    row["text"],
                    row["instruction"],
                    info["transcript"] or "",
                    status,
                    json.dumps({k: v for k, v in info.items() if k != "manifest"}, indent=2),
                    review.get("note", "") if review else "",
                    gr.Button(interactive=can_review),
                    gr.Button(interactive=can_review),
                    (key, sample, checksum),
                )
        return show(None, None)

    def review(key, sample, shown, accepted, note):
        if not shown or (key, sample) != tuple(shown[:2]):
            raise ValueError("Wait for the selected clip to load before reviewing it.")
        open_job(key).review(sample, accepted, note, audio_sha256=shown[2])

    def generate(key):
        state.invalidate_tts()
        open_job(key).generate_dataset()

    def freeze_dataset(key, level_loudness, clean_noise=False):
        if level_loudness or clean_noise:
            state.invalidate_tts()
        open_job(key).freeze_dataset(level_loudness=level_loudness, clean_noise=clean_noise)

    def preview_leveling(key, sample, enabled, clean_noise=False):
        if not (key and sample and (enabled or clean_noise)):
            return gr.Audio(value=None, visible=False), ""
        job = open_job(key)
        for row, folder, info, _ in batch_state(job)[2]:
            if row["sample_id"] != sample or not info["eligible"]:
                continue
            from ..finetuning.audio_processing import process_audio

            corrected, reports = process_audio(folder / "sample.wav", clean_noise=clean_noise, level_loudness=enabled)
            report = reports.get("loudness_leveling", {})
            noise = reports.get("noise_cleanup", {})
            notes = []
            if noise:
                count = len(noise.get("intervals_s", []))
                notes.append(
                    {
                        "applied": f"Quiet-noise reduction applied in {count} pauses.",
                        "no_safe_pause": "No safe pause to reduce.",
                        "kept_original": "Cleanup made the loudness check fail. The original will be used.",
                    }[noise["status"]]
                )
            status = report.get("status")
            if status == "applied":
                original = report["before_db"]
                leveled = report["after_db"]
                notes.append(
                    f"Opening {original[0]:+.1f} to {leveled[0]:+.1f} dB · "
                    f"Ending {original[1]:+.1f} to {leveled[1]:+.1f} dB relative to the middle"
                )
            elif status:
                notes.append(
                    {
                        "within_limit": "Opening and ending are within 5 dB of the middle.",
                        "unmeasurable": "This clip has too little measurable speech for the edge check.",
                        "outside_limit": "This clip still exceeds the loudness limit after bounded correction.",
                    }[status]
                )
            return gr.Audio(value=corrected, visible=corrected is not None), " ".join(notes)
        return gr.Audio(value=None, visible=False), ""

    def save_protocol(
        key, primary, improvement, wer, naturalness, adherence, similarity, listeners, texts, seeds, holdout
    ):
        job = open_job(key)
        if listeners is None or texts is None or int(listeners) != listeners or int(texts) != texts:
            raise ValueError("Enter whole numbers for listeners and test sentences.")
        if blocker := evaluation_blocker(job.planned(), int(texts)):
            raise ValueError(blocker)
        protocol(
            job,
            primary,
            improvement,
            wer,
            naturalness,
            adherence,
            similarity,
            int(listeners),
            int(texts),
            [int(s.strip()) for s in seeds.split(",")],
            holdout or None,
        )

    def fit(key, repo, interpreter, snapshot, is_trial):
        job = open_job(key)
        if blocker := training_blocker(job.root / "dataset"):
            raise ValueError(blocker)
        paths = training_paths(repo, interpreter, snapshot)
        state.invalidate_tts()
        if not is_trial:
            job.train(TrainConfig(*paths))
            return
        from ..finetuning.training import train

        with lock(job.root):
            root = job.root / "trial"
            if not root.exists():
                with transaction(root) as tmp:
                    shutil.copytree(job.root / "dataset", tmp / "dataset")
                    shutil.copy2(job.root / "config.json", tmp / "config.json")
                    protocol(BreezeFineTuneJob(tmp), **PROTOCOL_DEFAULTS)
            cancel = job.root / "cancel"
            cancel.unlink(missing_ok=True)
            job.state("trial_training")
            try:
                train(root / "dataset", root / "runs", TrainConfig(*paths, steps=10, save_every=5), cancel=cancel)
            except InterruptedError:
                job.state("trial_cancelled")
                raise
            except Exception as exc:
                job.state("trial_failed", error=str(exc))
                raise
            job.state("dataset_frozen")

    def preview(key, text, direction, cfg, seed):
        job = open_job(key)
        runs = job.root / "runs"
        if not (runs / "C/model/adapter.safetensors").is_file():
            runs = job.root / "trial/runs"
        if not (runs / "C/model/adapter.safetensors").is_file():
            raise ValueError("Complete training before previewing the voice.")
        if not text.strip() or not direction.strip() or seed is None or not 0 <= int(seed) < 2**32:
            raise ValueError("Enter a sentence, delivery direction, and a valid seed.")
        state.invalidate_tts()
        clips = []
        with tempfile.TemporaryDirectory(prefix="rho-voice-preview-") as tmp, lock(job.root):
            for arm in ("A", "B", "C"):
                model = runs / arm / "model" if arm != "A" else None
                path = Path(tmp) / f"{arm}.wav"
                with job.worker(model) as worker:
                    evidence = worker.breeze_candidate(
                        text=text.strip(),
                        instruction=direction.strip(),
                        cfg_scale=cfg,
                        job_id="studio-preview",
                        job_seed=int(seed),
                        output=str(path),
                        validate=False,
                    )
                identity(
                    evidence,
                    digest(model / "adapter.safetensors") if model else None,
                    digest(model / "model_manifest.json") if model else None,
                )
                clips.append(path)
                yield (*clips, *([None] * (3 - len(clips))))

    def build_pack(key):
        state.invalidate_tts()
        open_job(key).evaluate()

    def download_pack(key):
        if not key:
            return gr.DownloadButton(value=None, visible=False)
        job = open_job(key)
        evaluation_folder = job.root / "evaluation"
        pack = evaluation_folder / "pack"
        if not pack.is_dir():
            return gr.DownloadButton(value=None, visible=False)
        archive = evaluation_folder / "breeze-listening-pack.zip"
        if not archive.exists():
            with tempfile.TemporaryDirectory(dir=evaluation_folder) as tmp:
                staged = shutil.make_archive(str(Path(tmp) / archive.stem), "zip", pack)
                Path(staged).replace(archive)
        return gr.DownloadButton(value=str(archive), visible=True)

    def score_pack(key, files):
        if not files:
            raise ValueError("Add the completed rating CSVs first.")
        job = open_job(key)
        minimum = read(job.root / "protocol/protocol.json")["min_listeners"]
        try:
            rating_coverage(job.root / "evaluation/pack", files, minimum)
        except KeyError as exc:
            raise ValueError(f"The rating CSV is missing a required column: {exc}.") from exc
        score(job, files)

    def register(key, approved):
        state.invalidate_tts()
        job = open_job(key)
        model = add_registered_model(state.config, job, job.register_if_approved(approved))
        state.save()
        if tabs is not None:
            return (
                gr.Tabs(selected="generate"),
                gr.Dropdown(choices=model_choices().choices, value=model.id),
                gr.Dropdown(choices=voice_choices(model.id).choices, value=job.config["voice_id"]),
            )

    def status_for(key, *, verify_freeze=False):
        if not key:
            return "### Create a batch\nChoose a voice and the sentences you want to use.", "", "create", False
        job = open_job(key)
        info, rows, candidates = batch_state(job)
        stage = batch_stage(job, info["stage"])
        label = f"### {voice_name(job)} · Batch {key[:8]}"
        data = (job.root / "dataset").exists()
        counts, splits, seconds = review_totals(candidates)
        if data:
            manifest = read(job.root / "dataset/dataset_manifest.json")
            seconds = sum(manifest["seconds_by_style"].values())
            splits = {
                split: len((job.root / "dataset" / f"{split}.jsonl").read_text().splitlines()) for split in SPLITS
            }
        elif verify_freeze and len(candidates) == len(rows) and not counts["pending"]:
            _, splits, seconds = review_totals(candidates, check_duplicates=True)
        rendered = len(candidates)
        pending = counts["pending"]
        accepted, rejected, failed = (counts[k] for k in ("accepted", "rejected", "failed"))
        target = job.config["target_accepted_minutes"]
        review_line = (
            f"**{accepted + rejected} of {accepted + rejected + pending} reviewed** · "
            f"{accepted} accepted · {rejected} rejected · {failed} failed automated checks"
        )
        split_line = " · ".join(f"{count} {SPLITS[name]}" for name, count in ((s, splits[s]) for s in SPLITS))
        details = f"{review_line}\n\nAccepted clips · {split_line} · {seconds / 60:.2f} minutes"
        if target:
            details += f" of {target:g} required"
        if data and (leveling := manifest.get("loudness_leveling")) is not None:
            details += (
                f"\n\nLoudness leveling · {leveling.get('applied', 0)} corrected · "
                f"{leveling.get('within_limit', 0)} within limit · "
                f"{leveling.get('unmeasurable', 0)} unmeasurable · {leveling.get('outside_limit', 0)} outside limit"
            )
        if data and (cleanup := manifest.get("noise_cleanup")) is not None:
            details += (
                f"\n\nQuiet-noise reduction · {cleanup.get('applied', 0)} clips cleaned · "
                f"{cleanup.get('no_safe_pause', 0)} without a safe pause · "
                f"{cleanup.get('kept_original', 0)} kept after recheck"
            )
        if info.get("error"):
            details += f"\n\nLast error: {info['error']}"
        if stage == "interrupted":
            details += "\n\nThe previous run stopped. Resume the stage to continue."
        trained = (job.root / "runs/C/model/adapter.safetensors").exists()
        trial = (job.root / "trial/runs/C/model/adapter.safetensors").exists()
        scored = job.root / "evaluation/scored/summary.json"
        pack = (job.root / "evaluation/pack").exists()
        if stage == "registered":
            return (
                f"{label}\nAdapter registered. Open **Generate** and select the Breeze LoRA model.",
                details,
                "registered",
                False,
            )
        if stage in ACTIVE_STAGES and not (stage == "evaluating" and pack):
            if stage == "generating":
                generation = f"Generating · {rendered} of {len(rows)} clips complete"
                if rendered < len(rows):
                    rendered_ids = {row["sample_id"] for row, *_ in candidates}
                    current = next((row for row in rows if row["sample_id"] not in rendered_ids), None)
                    if current:
                        generation += f" · {current['style_group'].capitalize()}"
                        folder = job.root / "candidates"
                        temporary = next(folder.glob(f".{current['sample_id']}*"), None)
                        if temporary:
                            attempts = len(list(temporary.glob("attempt-*.json")))
                            generation += f" · Attempt {min(attempts + 1, 3)} of 3"
                state_path = job.root / "job_state.json"
                since = state_path.stat().st_mtime
                recent = [folder.joinpath("acceptance.json").stat().st_mtime for _, folder, _, _ in candidates]
                recent = sorted(t for t in recent if t >= since)
                if len(recent) >= 4 and rendered < len(rows):
                    estimate = (recent[-1] - recent[0]) / (len(recent) - 1) * (len(rows) - rendered)
                    low = max(1, round(estimate * 0.75 / 60))
                    high = max(2, round(estimate * 1.4 / 60))
                    generation += f" · Roughly {low}–{high} min left"
            elif stage == "evaluating":
                generation = "Building the blind listening pack"
            else:
                generation = "Running the 10-step trial" if stage == "trial_training" else "Training matched adapters"
            return f"{label}\n**{generation}**", details, "busy", False
        if not data:
            if rendered < len(rows) or stage in ("planned", "failed", "cancelled"):
                action = (
                    f"Generate {len(rows)} clips" if not rendered else f"Resume from {rendered} of {len(rows)} clips"
                )
                return f"{label}\n**Next: {action}**", planned_summary(rows) + "\n\n" + details, "generate", False
            if pending:
                clips = "clip" if pending == 1 else "clips"
                return f"{label}\n**Next: Review {pending} {clips}**", details, "review", False
            missing = [title for name, title in SPLITS.items() if not splits[name]]
            blockers = []
            if missing:
                blockers.append(
                    f"No accepted {' or '.join(missing)} clips. "
                    "Review eligible takes or create a batch with more sentences."
                )
            if seconds < target * 60:
                blockers.append("Accepted duration is below the batch target.")
            if blockers:
                return f"{label}\n**Dataset can’t be frozen yet.** {' '.join(blockers)}", details, "review", False
            return f"{label}\n**Next: Freeze dataset**", details, "review", True
        if scored.exists():
            result = read(scored)
            result_label = result["decision"].capitalize()
            details += (
                f"\n\n**Evaluation: {result_label}** · {result['listeners']} complete listeners"
                f" · {result['texts']} test sentences."
            )
            if result["decision"] != "pass":
                details += (
                    " Registration requires a passing evaluation. Check the score details for coverage or margins."
                )
            action = "Next: Approve and register" if result["decision"] == "pass" else "Review evaluation results"
            return f"{label}\n**{action}**", details, "evaluation", False
        if pack:
            return f"{label}\n**Next: Download the listening pack and collect ratings**", details, "evaluation", False
        if trained:
            return (
                f"{label}\n**Next: Build the blind listening pack** · You can also preview the adapters.",
                details,
                "trained",
                False,
            )
        blocker = evaluation_blocker(rows, 2)
        if blocker:
            details += f"\n\n{blocker} You can still run or preview a training trial."
        if blocker := training_blocker(job.root / "dataset"):
            details += f"\n\n{blocker} Create a revised batch with more matched deliveries."
            return f"{label}\n**Dataset frozen. Training needs more matched clips.**", details, "setup", False
        next_step = "Preview the trial adapters" if trial else "Set up training"
        return f"{label}\n**Dataset frozen. Next: {next_step}**", details, "setup", False

    def refresh(key, minimum=10, approved=False):
        card, details, step, can_freeze = status_for(key, verify_freeze=True)
        if not key:
            return (
                card,
                details,
                gr.Button(visible=False),
                gr.Button(visible=False),
                gr.Accordion(open=True),
                gr.Accordion(visible="hidden"),
                gr.Button(interactive=False),
                gr.Accordion(visible="hidden"),
                gr.Accordion(visible="hidden"),
                gr.Accordion(visible="hidden"),
                gr.Button(interactive=False),
                gr.Button(interactive=False),
                gr.Button(interactive=False),
                gr.Button(interactive=False),
                gr.Button(interactive=False),
                gr.Button(interactive=False),
                "",
                gr.Checkbox(interactive=False),
                gr.Checkbox(interactive=False),
            )
        job = open_job(key)
        frozen = (job.root / "dataset").exists()
        locked = job.root / "protocol/protocol.json"
        scored = job.root / "evaluation/scored/summary.json"
        trial = (job.root / "trial/runs/C/model/adapter.safetensors").exists()
        trained = (job.root / "runs/C/model/adapter.safetensors").exists()
        packed = (job.root / "evaluation/pack").exists()
        trained_or_trial = trained or trial
        busy = step == "busy"
        can_train = frozen and not busy and not training_blocker(job.root / "dataset")
        locked_evaluation_blocker = (
            evaluation_blocker(job.planned(), read(locked)["min_texts"]) if locked.exists() else ""
        )
        score_summary = read(scored) if scored.exists() else {}
        score_details = ""
        if score_summary:
            lines = []
            for metric, threshold in score_summary["thresholds"].items():
                interval = score_summary["intervals"].get(metric)
                if interval:
                    lines.append(
                        f"- {metric.replace('_', ' ')}: {interval[0]:.3f} to {interval[1]:.3f}"
                        f" (required lower bound {threshold:.3f})"
                    )
            score_details = "\n".join(lines) or "Insufficient rating, sentence, delivery, or speaker-check coverage."
            invalid = [
                f"- Arm {arm}: {stats['invalid_audio']} unusable clips"
                for arm, stats in score_summary["arms"].items()
                if stats.get("invalid_audio")
            ]
            if invalid:
                score_details = "\n".join(invalid)
        generation = card.split("**Next: ")[-1].rstrip("*") if step == "generate" else "Generate clips"
        return (
            card,
            details,
            gr.Button(value=generation, visible=step == "generate"),
            gr.Button(visible=busy),
            gr.Accordion(open=False),
            gr.Accordion(visible=True if batch_state(job)[2] else "hidden", open=step == "review"),
            gr.Button(interactive=can_freeze),
            gr.Accordion(visible=True if frozen else "hidden", open=frozen and not trained_or_trial),
            gr.Accordion(visible=True if trained_or_trial else "hidden", open=trained_or_trial and not packed),
            gr.Accordion(visible=True if trained or packed else "hidden", open=trained or packed),
            gr.Button(interactive=can_train and not trial and not trained),
            gr.Button(
                interactive=frozen
                and not busy
                and not locked.exists()
                and minimum is not None
                and int(minimum) == minimum
                and minimum >= 2
                and not evaluation_blocker(job.planned(), minimum)
            ),
            gr.Button(interactive=can_train and not trained and locked.exists() and not locked_evaluation_blocker),
            gr.Button(interactive=trained and not packed and not busy),
            gr.Button(interactive=packed and not scored.exists()),
            gr.Button(interactive=approved and score_summary.get("decision") == "pass" and step != "registered"),
            score_details,
            gr.Checkbox(interactive=not frozen and not busy),
            gr.Checkbox(interactive=not frozen and not busy),
        )

    with gr.Tab("Voice fine-tuning", id="voice-fine-tuning") as tab:
        initial_batches = batch_choices()
        job_id = gr.Dropdown(
            label="Batch",
            choices=initial_batches.choices,
            value=initial_batches.value,
            interactive=True,
        )
        with gr.Group():
            card = gr.Markdown()
            details = gr.Markdown()
            render = gr.Button("Generate clips", variant="primary", visible=False)
            cancel = gr.Button("Cancel at next safe boundary", visible=False)
        with gr.Accordion("Create or revise a batch", open=True) as setup:
            reuse = gr.Button("Create revised batch using selected settings")
            voice = gr.Dropdown(label="Source voice", choices=voices(), interactive=True)
            consent = gr.Textbox(label="Speaker permission for cloning and research training")
            texts = gr.Textbox(value="\n".join(PILOT_TEXT), label="Sentences, one per line", lines=5)
            styles = gr.CheckboxGroup(
                label="Deliveries to generate",
                choices=[(s.capitalize(), s) for s in STYLES],
                value=list(DEFAULT_STYLES),
                interactive=True,
            )
            plan_info = gr.Markdown("Choose a source voice to preview the batch.")
            with gr.Accordion("Advanced generation and calibration settings", open=False):
                classifier = gr.Textbox(label="Calibrated accent classifier path")
                with gr.Row():
                    sim = gr.Number(label="Minimum speaker similarity")
                    accent = gr.Number(label="Maximum accent drift")
                    minutes = gr.Number(value=0, label="Minimum accepted minutes", minimum=0)
                with gr.Row():
                    scales = [
                        gr.Slider(
                            1, 8, step=0.5, value=1 if s == "neutral" else 4, label=f"{s.capitalize()} guidance (CFG)"
                        )
                        for s in STYLES
                    ]
                temperature = gr.Number(label="Teacher temperature (optional)")
                preset = gr.Dropdown(choices=["matched", "balanced"], value="matched", label="Expression coverage")
            create_btn = gr.Button("Create batch", variant="primary")
        with gr.Accordion("Review generated clips", open=False, visible="hidden") as reviewing:
            view = gr.Radio(
                ["Needs review", "Reviewed", "Failed checks", "All clips"], value="Needs review", label="Show"
            )
            sample = gr.Dropdown(label="Candidate", interactive=True)
            with gr.Row():
                audio = gr.Audio(label="Listen to the candidate", interactive=False)
                with gr.Column():
                    expected = gr.Textbox(label="Expected words", interactive=False)
                    instruction = gr.Textbox(label="Requested delivery", interactive=False)
                    transcript = gr.Textbox(label="Automated transcript", interactive=False)
                    qc = gr.Textbox(label="Check results", interactive=False)
            with gr.Accordion("Technical details", open=False):
                evidence = gr.Textbox(label="QC evidence", interactive=False)
            note = gr.Textbox(label="Review note or rejection reason")
            with gr.Row():
                accept = gr.Button("Accept and next", variant="primary", interactive=False)
                reject = gr.Button("Reject and next", interactive=False)
            level_loudness = gr.Checkbox(
                label="Apply loudness leveling when freezing",
                value=False,
                info="Use a gain ramp of up to 6 dB. Listen to the preview before accepting a clip.",
            )
            clean_noise = gr.Checkbox(
                label="Reduce background noise in quiet pauses",
                value=False,
                info="Reduce steady noise in quiet pauses by up to 6 dB before gain leveling.",
            )
            leveled_preview = gr.Audio(label="Listen after audio processing", visible=False, interactive=False)
            leveling_status = gr.Markdown()
            freeze = gr.Button("Freeze dataset", variant="primary", interactive=False)

        with gr.Accordion("Set up training", open=False, visible="hidden") as training:
            trainer_default, python_default, model_default = training_defaults()
            with gr.Accordion("Trainer and model paths", open=not bool(trainer_default and model_default)):
                trainer = gr.Textbox(value=trainer_default, label="Pinned trainer checkout")
                python = gr.Textbox(value=python_default, label="Training Python")
                model = gr.Textbox(value=model_default, label="Pinned Breeze snapshot")
                validate = gr.Button("Check training setup")
                paths_result = gr.Markdown()
            trial = gr.Button("Run 10-step trial", variant="primary", interactive=False)
            gr.Markdown("A trial lets you preview both adapters. Scored training uses a locked evaluation protocol.")
            with gr.Accordion("Evaluation protocol for scored training", open=False):
                primary = gr.Dropdown(
                    ["adherence", "stability", "resemblance"], value="adherence", label="Main improvement"
                )
                with gr.Row():
                    gain = gr.Number(value=0.25, label="Minimum improvement")
                    wer = gr.Number(value=0.02, label="Maximum word-error increase")
                    naturalness = gr.Number(value=0.25, label="Maximum naturalness drop")
                    adherence = gr.Number(value=0.1, label="Maximum adherence drop")
                    similarity = gr.Number(value=0.75, label="Minimum speaker similarity")
                with gr.Row():
                    listeners = gr.Number(value=3, precision=0, label="Required listeners")
                    test_texts = gr.Number(value=10, precision=0, label="Required distinct test sentences")
                    seeds = gr.Textbox(value="1701, 1702", label="Inference seeds, comma-separated")
                holdout = gr.Textbox(label="Independent recording path (required for resemblance)")
                protocol_status = gr.Markdown()
                freeze_protocol = gr.Button("Freeze evaluation protocol", interactive=False)
            train_btn = gr.Button("Train for scored evaluation · 100 steps per adapter", interactive=False)

        with gr.Accordion("Preview and compare voices", open=False, visible="hidden") as comparison:
            preview_text = gr.Textbox(label="New sentence", value="I can't believe we finally made it to the top!")
            preview_direction = gr.Textbox(
                label="Requested delivery", value="Let relief turn into quiet excitement as you reach the final words."
            )
            with gr.Row():
                preview_cfg = gr.Slider(1, 8, value=4, step=0.5, label="Guidance (CFG)")
                preview_seed = gr.Number(value=1701, precision=0, label="Seed")
            preview_btn = gr.Button("Generate comparison clips", variant="primary")
            with gr.Row():
                original = gr.Audio(label="Original clone", interactive=False)
                neutral = gr.Audio(label="Neutral-direction adapter", interactive=False)
                expressive = gr.Audio(label="Expressive-direction adapter", interactive=False)
            revise = gr.Button("Create revised batch")

        with gr.Accordion("Listening evaluation and registration", open=False, visible="hidden") as evaluation:
            build_btn = gr.Button("Build blind listening pack", variant="primary", interactive=False)
            download = gr.DownloadButton("Download listening pack", visible=False)
            ratings = gr.File(
                label="Completed rating CSVs", file_types=[".csv"], file_count="multiple", type="filepath"
            )
            score_btn = gr.Button("Score locked ratings", interactive=False)
            results = gr.Markdown()
            approval = gr.Checkbox(label="I approve the listening results and this checkpoint")
            register_btn = gr.Button("Register and open in Generate", variant="primary", interactive=False)
        timer = gr.Timer(value=3)
        last_status = gr.State()
        shown = gr.State()

        fields = [voice, consent, classifier, sim, accent, texts, minutes, preset, styles, temperature, *scales]
        panels = [
            card,
            details,
            render,
            cancel,
            setup,
            reviewing,
            freeze,
            training,
            comparison,
            evaluation,
            trial,
            freeze_protocol,
            train_btn,
            build_btn,
            score_btn,
            register_btn,
            results,
            level_loudness,
            clean_noise,
        ]
        audio_outputs = [audio, expected, instruction, transcript, qc, evidence, note, accept, reject, shown]
        status_inputs = [job_id, test_texts, approval]

        def protocol_hint(key, minimum):
            if not key:
                return ""
            job = open_job(key)
            path = job.root / "protocol/protocol.json"
            if path.is_file():
                return "Protocol frozen. " + evaluation_blocker(job.planned(), read(path)["min_texts"])
            return evaluation_blocker(job.planned(), int(minimum or 0))

        def after(event, *, clips=False):
            event.then(refresh, status_inputs, panels, queue=False)
            if clips:
                event.then(list_candidates, [job_id, view], sample, queue=False)
            return event

        enter = tab.select(
            lambda key: (batch_choices(key), gr.Dropdown(choices=voices())),
            job_id,
            [job_id, voice],
            queue=False,
        )
        after(enter, clips=True)
        enter.then(guarded(download_pack), job_id, download)
        enter.then(protocol_hint, [job_id, test_texts], protocol_status, queue=False)
        job_id.change(refresh, status_inputs, panels, queue=False)
        approval.change(refresh, status_inputs, panels, queue=False)
        test_texts.change(refresh, status_inputs, panels, queue=False)
        job_id.change(list_candidates, [job_id, view], sample, queue=False)
        job_id.change(lambda: (False, False), outputs=[level_loudness, clean_noise], queue=False)
        job_id.change(
            lambda: (None, None, None, None, False),
            outputs=[original, neutral, expressive, ratings, approval],
            queue=False,
        )
        job_id.change(guarded(download_pack), job_id, download)
        for component in (job_id, test_texts):
            component.change(protocol_hint, [job_id, test_texts], protocol_status, queue=False)
        for field in fields:
            field.change(plan_preview, fields, plan_info, queue=False)
        reuse.click(guarded(reuse_settings), job_id, [*fields, setup])
        revise.click(guarded(reuse_settings), job_id, [*fields, setup])
        create_btn.click(guarded(create), fields, [job_id, setup])
        after(render.click(guarded(generate), job_id, concurrency_id="tts"), clips=True)
        cancel.click(lambda key: open_job(key).cancel(), job_id, queue=False)
        view.change(list_candidates, [job_id, view], sample, queue=False)
        sample.change(show, [job_id, sample], audio_outputs, queue=False)
        for component in (sample, level_loudness, clean_noise):
            component.change(
                guarded(preview_leveling),
                [job_id, sample, level_loudness, clean_noise],
                [leveled_preview, leveling_status],
                queue=False,
            )
        review_inputs = [job_id, sample, shown, note]
        after(accept.click(guarded(lambda k, s, a, n: review(k, s, a, True, n)), review_inputs), clips=True)
        after(reject.click(guarded(lambda k, s, a, n: review(k, s, a, False, n)), review_inputs), clips=True)
        after(freeze.click(guarded(freeze_dataset), [job_id, level_loudness, clean_noise], concurrency_id="tts"))
        path_fields = [trainer, python, model]
        validate.click(
            guarded(lambda *p: (training_paths(*p), "Trainer, Python dependencies, and base snapshot found.")[1]),
            path_fields,
            paths_result,
        )
        protocol_fields = [
            primary,
            gain,
            wer,
            naturalness,
            adherence,
            similarity,
            listeners,
            test_texts,
            seeds,
            holdout,
        ]
        after(freeze_protocol.click(guarded(save_protocol), [job_id, *protocol_fields])).then(
            protocol_hint,
            [job_id, test_texts],
            protocol_status,
            queue=False,
        )
        after(trial.click(guarded(lambda k, *p: fit(k, *p, True)), [job_id, *path_fields], concurrency_id="tts"))
        after(train_btn.click(guarded(lambda k, *p: fit(k, *p, False)), [job_id, *path_fields], concurrency_id="tts"))
        preview_btn.click(
            preview,
            [job_id, preview_text, preview_direction, preview_cfg, preview_seed],
            [original, neutral, expressive],
            concurrency_id="tts",
        )
        after(build_btn.click(guarded(build_pack), job_id, concurrency_id="tts")).success(
            guarded(download_pack), job_id, download
        )
        after(score_btn.click(guarded(score_pack), [job_id, ratings]))
        registration_outputs = [tabs, generate_model, generate_voice] if tabs is not None else None
        after(register_btn.click(guarded(register), [job_id, approval], registration_outputs, concurrency_id="tts"))

        def tick(key, minimum, approved, previous, selected_view):
            job = open_job(key) if key else None
            stage = batch_stage(job, read(job.root / "job_state.json")["stage"]) if job else None
            current = (key, stage)
            active = stage in ACTIVE_STAGES
            if not active and current == previous:
                return tuple(gr.skip() for _ in range(len(panels) + 4))
            candidate_update = gr.skip()
            pack_update = gr.skip()
            protocol_update = gr.skip()
            if not active and current != previous:
                candidate_update = list_candidates(key, selected_view)
                pack_update = download_pack(key)
                protocol_update = protocol_hint(key, minimum)
            return (*refresh(key, minimum, approved), current, candidate_update, pack_update, protocol_update)

        timer.tick(
            tick,
            [*status_inputs, last_status, view],
            [*panels, last_status, sample, download, protocol_status],
            queue=False,
        )

    return tab, job_id, batch_choices
