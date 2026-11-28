"""Locked matched evaluation with blinded ratings and paired decision intervals."""

import csv
import hashlib
import math
import random
import secrets
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from .planner import words
from .storage import BASE, ROOT, digest, lock, read, rows, transaction, verify_bundle, write

ARMS = ("A", "B", "C")


def protocol(
    job,
    primary,
    improvement,
    wer_margin,
    naturalness_margin,
    adherence_margin,
    minimum_similarity,
    minimum_listeners,
    minimum_texts,
    seeds,
    holdout=None,
):
    if primary not in ("stability", "resemblance", "adherence"):
        raise ValueError("Choose stability, resemblance or adherence")
    if primary == "resemblance" and not holdout:
        raise ValueError("Improved resemblance requires independent held-out real speech")
    if min(minimum_listeners, minimum_texts) < 2:
        raise ValueError("At least two listeners and texts are needed for uncertainty estimates")
    limits = [improvement, wer_margin, naturalness_margin, adherence_margin, minimum_similarity]
    if not all(math.isfinite(v) and v >= 0 for v in limits) or improvement <= 0 or minimum_similarity > 1:
        raise ValueError("Invalid evaluation margins")
    if not seeds or len(seeds) != len(set(seeds)) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("Supply distinct unsigned 32-bit inference seeds")
    with lock(job.root), transaction(job.root / "protocol") as tmp:
        dataset = verify_bundle(job.root / "dataset")
        if (job.root / "runs/inputs.json").exists():
            raise ValueError("Freeze the protocol before training")
        sha = None
        if holdout:
            sha = digest(holdout)
            if sha == job.config["reference_sha256"] or sha in dataset["files"].values():
                raise ValueError("The evaluation recording overlaps training or conditioning")
            shutil.copyfile(holdout, tmp / "holdout.wav")
        write(
            tmp / "protocol.json",
            dict(
                primary=primary,
                improvement=improvement,
                wer_margin=wer_margin,
                naturalness_margin=naturalness_margin,
                adherence_margin=adherence_margin,
                min_similarity=minimum_similarity,
                min_listeners=minimum_listeners,
                min_texts=minimum_texts,
                seeds=seeds,
                holdout_sha256=sha,
                dataset_sha256=digest(job.root / "dataset/dataset_manifest.json"),
                bootstrap_seed=9071,
            ),
        )


def wer(target, transcript):
    expected, actual = words(target).split(), words(transcript).split()
    prev = list(range(len(actual) + 1))
    for i, word in enumerate(expected, 1):
        cur = [i]
        for j, other in enumerate(actual, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (word != other)))
        prev = cur
    return prev[-1] / len(expected)


def identity(evidence, expected, manifest_sha256=None):
    model = evidence["manifest"]["model"]
    if model["revision"] != BASE or "adapter_sha256" not in model or model["adapter_sha256"] != expected:
        raise ValueError("Worker model identity differs from the locked comparison")
    if manifest_sha256 is not None and model.get("adapter_manifest_sha256") != manifest_sha256:
        raise ValueError("Worker adapter manifest differs from the locked comparison")


def evaluate(job):
    dataset = job.root / "dataset"
    root = job.root / "evaluation"
    with lock(job.root):
        verify_bundle(dataset)
        config = read(job.root / "protocol/protocol.json")
        from .training import verify_training_protocol

        verify_training_protocol(job.root)
        if config["dataset_sha256"] != digest(dataset / "dataset_manifest.json"):
            raise ValueError("Evaluation dataset changed")
        holdout = job.root / "protocol/holdout.wav"
        if config["holdout_sha256"] and digest(holdout) != config["holdout_sha256"]:
            raise ValueError("Evaluation speaker reference changed")
        models = {a: job.root / "runs" / a / "model" for a in ("B", "C")}
        hashes = {arm: digest(path / "adapter.safetensors") for arm, path in models.items()}
        hashes["A"] = None
        if hashes["B"] == hashes["C"]:
            raise ValueError("Control and experimental checkpoints are identical")
        root.mkdir(mode=0o700, exist_ok=True)
        manifests = {arm: digest(path / "model_manifest.json") for arm, path in models.items()}
        for arm, path in models.items():
            meta = read(path / "model_manifest.json")
            if (
                meta["arm"] != arm
                or meta["dataset_sha256"] != config["dataset_sha256"]
                or meta["adapter_sha256"] != hashes[arm]
                or meta["base_revision"] != BASE
            ):
                raise ValueError("Selected checkpoint provenance mismatch")
        frozen = dict(arms=hashes, manifests=manifests, protocol=digest(job.root / "protocol/protocol.json"))
        if (root / "lock.json").exists() and read(root / "lock.json") != frozen:
            raise ValueError("Checkpoints or protocol differ from the locked test")
        write(root / "lock.json", frozen)
        if (root / "pack").exists():
            if read(job.root / "job_state.json")["stage"] == "evaluating":
                job.state("approval_pending")
            return root / "pack"
        (job.root / "cancel").unlink(missing_ok=True)
        job.state("evaluating")
        try:
            records = []
            test_items = [row for row in job.planned() if row["split"] == "test"]
            for arm in ARMS:
                with job.worker(models.get(arm)) as worker:
                    # Preserve separate regression evidence for ordinary cloning, CFG and inline vocal events.
                    for name, text, instruction, cfg in (
                        ("clone", test_items[0]["text"], None, 1.0),
                        ("vocal-event", "(sigh) " + test_items[0]["text"], test_items[0]["instruction"], 4.0),
                    ):
                        if (job.root / "cancel").exists():
                            raise InterruptedError("Evaluation cancelled")
                        dest = root / "regressions" / arm / name
                        if not dest.exists():
                            with transaction(dest) as tmp:
                                evidence = worker.breeze_candidate(
                                    text=text,
                                    instruction=instruction,
                                    cfg_scale=cfg,
                                    job_id=test_items[0]["sample_id"],
                                    job_seed=config["seeds"][0],
                                    output=str(tmp / "sample.wav"),
                                    validate=False,
                                )
                                identity(evidence, hashes[arm], manifests.get(arm))
                                write(tmp / "evidence.json", evidence)
                    for item in test_items:
                        for seed in config["seeds"]:
                            if (job.root / "cancel").exists():
                                raise InterruptedError("Evaluation cancelled")
                            dest = root / "outputs" / arm / f"{item['sample_id']}-{seed}"
                            if not dest.exists():
                                with transaction(dest) as tmp:
                                    evidence = worker.breeze_candidate(
                                        text=item["text"],
                                        instruction=item["instruction"],
                                        cfg_scale=item["cfg_scale"],
                                        job_seed=seed,
                                        job_id=hashlib.sha256(item["text"].encode()).hexdigest(),
                                        output=str(tmp / "sample.wav"),
                                        scoring_reference=str(holdout) if config["holdout_sha256"] else None,
                                    )
                                    identity(evidence, hashes[arm], manifests.get(arm))
                                    write(tmp / "evidence.json", evidence)
                            evidence = read(dest / "evidence.json")
                            # Older cached evidence predates the worker's manifest checksum.
                            cached_manifest = evidence["manifest"]["model"].get("adapter_manifest_sha256")
                            identity(evidence, hashes[arm], manifests.get(arm) if cached_manifest is not None else None)
                            if evidence["audio_sha256"] != digest(dest / "sample.wav"):
                                raise ValueError("Evaluation waveform changed")
                            records.append(
                                dict(
                                    arm=arm,
                                    text=item["text"],
                                    instruction=item["instruction"],
                                    style=item["style_group"],
                                    seed=seed,
                                    path=str(dest / "sample.wav"),
                                    seconds=evidence["seconds"],
                                    inference_seconds=evidence["inference_seconds"],
                                    wer=wer(item["text"], evidence["transcript"]),
                                    similarity=evidence["similarity"],
                                    speaker_judged=evidence["speaker_judged"],
                                    audio_passed=evidence["audio_passed"],
                                    audio_sha256=evidence["audio_sha256"],
                                )
                            )
            secrets.SystemRandom().shuffle(records)
            with transaction(root / "pack") as tmp:
                key = {}
                with (tmp / "ratings.csv").open("w", newline="") as out:
                    writer = csv.writer(out)
                    writer.writerow(["clip", "text", "instruction", "listener", "adherence", "naturalness"])
                    for i, row in enumerate(records):
                        clip = f"clip-{i:05d}.wav"
                        shutil.copyfile(row["path"], tmp / clip)
                        writer.writerow([clip, row["text"], row["instruction"], "", "", ""])
                        key[clip] = row
                write(root / "private-key.json", key)
        except InterruptedError:
            job.state("cancelled")
            raise
        except Exception as exc:
            job.state("evaluation_failed", error=str(exc))
            raise
        job.state("approval_pending")
        return root / "pack"


def score(job, ratings):
    with lock(job.root):
        root = job.root / "evaluation"
        config = read(job.root / "protocol/protocol.json")
        frozen = read(root / "lock.json")
        if frozen["protocol"] != digest(job.root / "protocol/protocol.json"):
            raise ValueError("Protocol changed")
        key = read(root / "private-key.json")
        scores = defaultdict(dict)
        for path in ratings:
            with Path(path).open(newline="") as stream:
                for row in csv.DictReader(stream):
                    clip, listener = row["clip"], row["listener"].strip()
                    if clip not in key or not listener or listener in scores[clip]:
                        raise ValueError("Unknown clip, missing listener or duplicate rating")
                    if row["text"] != key[clip]["text"] or row["instruction"] != key[clip]["instruction"]:
                        raise ValueError("Rating sheet prompt differs from the blinded listening pack")
                    pair = [float(row[field]) for field in ("adherence", "naturalness")]
                    if not all(1 <= n <= 5 for n in pair):
                        raise ValueError("Ratings must be between one and five")
                    scores[clip][listener] = pair
        listeners = sorted(set.intersection(*(set(scores[clip]) for clip in key)))
        texts = sorted({r["text"] for r in key.values()})
        coverage = len(listeners) >= config["min_listeners"] and len(texts) >= config["min_texts"]
        by_text = defaultdict(list)
        invalid_audio = dict.fromkeys(ARMS, 0)
        for clip, row in key.items():
            by_text[row["text"]].append((row, scores[clip]))
            path = root / "pack" / clip
            if digest(path) != row["audio_sha256"]:
                raise ValueError("Blind listening waveform changed")
            audio_passed = row.get("audio_passed")
            if audio_passed is None:
                # Existing packs did not include the signal verdict in the scoring key.
                import soundfile as sf

                samples, rate = sf.read(path, dtype="float32")
                audio_passed = (
                    rate == 24000 and samples.ndim == 1 and samples.size and 1e-5 <= np.max(np.abs(samples)) < 1
                )
            invalid_audio[row["arm"]] += not audio_passed
        from .planner import DEFAULT_STYLES

        styles = set(DEFAULT_STYLES).union(job.config.get("style_cfg") or {})
        coverage &= all(row["speaker_judged"] for row in key.values())
        coverage &= all({row["style"] for row, _ in group} == styles for group in by_text.values())
        limits = dict(
            wer=-config["wer_margin"],
            neutral_naturalness=-config["naturalness_margin"],
            adherence=-config["adherence_margin"],
            primary=config["improvement"],
        )
        limits.update({style: config["min_similarity"] for style in styles})

        def sample(selected_texts, raters):
            values = defaultdict(list)
            for t in selected_texts:
                stats = {}
                for arm in ("A", "C"):
                    group = [(r, s) for r, s in by_text[t] if r["arm"] == arm]
                    similarities = [r["similarity"] for r, _ in group]
                    stats[arm] = dict(
                        wer=-statistics.mean(r["wer"] for r, _ in group),
                        neutral_naturalness=statistics.mean(
                            s[listener][1] for r, s in group if r["style"] == "neutral" for listener in raters
                        ),
                        adherence=statistics.mean(s[listener][0] for r, s in group for listener in raters),
                        resemblance=statistics.mean(similarities),
                        stability=-statistics.pvariance(similarities),
                    )
                    if arm == "C":
                        for style in styles:
                            values[style].append(
                                statistics.mean(r["similarity"] for r, _ in group if r["style"] == style)
                            )
                for metric in ("wer", "neutral_naturalness", "adherence"):
                    values[metric].append(stats["C"][metric] - stats["A"][metric])
                values["primary"].append(stats["C"][config["primary"]] - stats["A"][config["primary"]])
            return {k: statistics.mean(v) for k, v in values.items()}

        intervals = {}
        decision = "fail" if invalid_audio["C"] else "inconclusive"
        if coverage and not any(invalid_audio.values()):
            rng = random.Random(config["bootstrap_seed"])
            estimates = [
                sample(rng.choices(texts, k=len(texts)), rng.choices(listeners, k=len(listeners))) for _ in range(1000)
            ]
            intervals = {k: list(map(float, np.quantile([e[k] for e in estimates], [0.025, 0.975]))) for k in limits}
            if all(intervals[k][0] >= threshold for k, threshold in limits.items()):
                decision = "pass"
            elif any(intervals[k][1] < threshold for k, threshold in limits.items()):
                decision = "fail"
        arm_summary = {}
        for arm in ARMS:
            clips = [clip for clip, row in key.items() if row["arm"] == arm]
            arm_summary[arm] = dict(
                clips=len(clips),
                invalid_audio=invalid_audio[arm],
                rtf=sum(key[c]["inference_seconds"] for c in clips) / sum(key[c]["seconds"] for c in clips),
                similarity_by_style={
                    style: [key[c]["similarity"] for c in clips if key[c]["style"] == style] for style in sorted(styles)
                },
                neutral_naturalness=statistics.mean(
                    scores[c][listener][1] for c in clips if key[c]["style"] == "neutral" for listener in listeners
                )
                if listeners
                else None,
                mean_wer=statistics.mean(key[c]["wer"] for c in clips),
                mean_similarity=statistics.mean(key[c]["similarity"] for c in clips),
                mean_adherence=statistics.mean(scores[c][listener][0] for c in clips for listener in listeners)
                if listeners
                else None,
            )
        summary = dict(
            decision=decision,
            listeners=len(listeners),
            texts=len(texts),
            thresholds=limits,
            intervals=intervals,
            arms=arm_summary,
            locked=frozen,
            ratings_sha256=[digest(p) for p in ratings],
        )
        with transaction(root / "scored") as tmp:
            write(tmp / "summary.json", summary)
        return summary


def register(job, approved, registry=ROOT / "models"):
    if approved is not True:
        raise ValueError("Explicit listening and checkpoint approval required")
    with lock(job.root):
        summary = read(job.root / "evaluation/scored/summary.json")
        verify_bundle(job.root / "dataset")
        if summary["locked"]["protocol"] != digest(job.root / "protocol/protocol.json"):
            raise ValueError("Protocol changed after evaluation")
        if summary["decision"] != "pass" or summary["locked"] != read(job.root / "evaluation/lock.json"):
            raise ValueError("Registration requires a passing locked evaluation")
        source = job.root / "runs/C/model"
        sha = summary["locked"]["arms"]["C"]
        manifest_sha = summary["locked"]["manifests"]["C"]
        if digest(source / "model_manifest.json") != manifest_sha:
            raise ValueError("Adapter configuration changed after evaluation")
        if digest(source / "adapter.safetensors") != sha:
            raise ValueError("Adapter changed after evaluation")
        item = rows(job.root / "dataset/test.jsonl")[0]
        target = registry / (job.root.name + "-" + sha[:12])
        if target.exists():
            if digest(target / "adapter.safetensors") != sha or digest(target / "model_manifest.json") != manifest_sha:
                raise ValueError("Existing registry entry differs")
            job.state("registered", adapter=str(target))
            return target
        with transaction(target) as tmp:
            shutil.copytree(source, tmp, dirs_exist_ok=True)
            with job.worker(tmp) as worker:
                for cfg in (1, 4):
                    evidence = worker.breeze_candidate(
                        text=item["text"],
                        instruction=item["instruction"],
                        cfg_scale=cfg,
                        job_id=item["sample_id"],
                        job_seed=item["seed"],
                        output=str(tmp / f"smoke-{cfg}.wav"),
                        validate=False,
                    )
                    identity(evidence, sha, manifest_sha)
                    if evidence["audio_passed"] is not True:
                        raise ValueError("Unusable registration smoke output")
                    write(tmp / f"smoke-{cfg}.json", evidence)
            write(tmp / "evaluation_summary.json", summary)
        job.state("registered", adapter=str(target))
        return target
