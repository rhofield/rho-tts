"""Persistent single-speaker pilot, with an immutable portable dataset."""

import math
import shutil
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

from .planner import PILOT_TEXT, plan, transcript_matches
from .quality import repeated_take, waveform_signature
from .storage import (
    BASE,
    REQUIRED_CHECKS,
    ROOT,
    digest,
    inside,
    lock,
    read,
    transaction,
    verify_bundle,
    write,
    write_rows,
)


@dataclass(frozen=True)
class DatasetPlan:
    voice_id: str
    consent_record: str
    classifier: str
    min_similarity: float
    accent_threshold: float
    target_accepted_minutes: float = 0
    cfg_scale: float = 4
    seed: int = 42
    expression_preset: str = "matched"
    temperature: float | None = None
    style_cfg: dict[str, float] | None = None


class BreezeFineTuneJob:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.config = read(self.root / "config.json")

    @classmethod
    def create(cls, spec, texts=PILOT_TEXT, root=ROOT, config=None):
        from ..ui.config import load_config

        if not spec.consent_record.strip():
            raise ValueError("Record explicit permission for cloning and research training")
        if not (0 < spec.min_similarity <= 1 and 0 < spec.accent_threshold <= 1):
            raise ValueError("Provide calibrated speaker and accent thresholds in (0, 1]")
        if not math.isfinite(spec.target_accepted_minutes) or spec.target_accepted_minutes < 0:
            raise ValueError("Invalid target minutes")
        profile = (config or load_config()).voices[spec.voice_id]
        if not profile.reference_audio or not (profile.reference_text or "").strip():
            raise ValueError("Select a voice with audio and a checked transcript")
        dest = root / "jobs" / uuid4().hex
        with transaction(dest) as tmp:
            source = tmp / "source"
            source.mkdir()
            source_audio = Path(profile.reference_audio)
            reference = source / ("reference" + source_audio.suffix.lower())
            shutil.copyfile(source_audio, reference)
            (source / "transcript.txt").write_bytes(profile.reference_text.encode("utf-8"))
            classifier = Path(spec.classifier).resolve(strict=True)
            records = list(
                plan(texts, profile.reference_text, spec.seed, spec.cfg_scale, spec.expression_preset, spec.style_cfg)
            )
            write(tmp / "plan.json", records)
            write(
                tmp / "config.json",
                dict(
                    asdict(spec),
                    schema_version=1,
                    classifier=str(classifier),
                    classifier_sha256=digest(classifier),
                    reference=reference.relative_to(tmp).as_posix(),
                    reference_sha256=digest(reference),
                    transcript_sha256=digest(source / "transcript.txt"),
                    plan_sha256=digest(tmp / "plan.json"),
                ),
            )
            write(tmp / "job_state.json", {"stage": "planned"})
        return cls(dest)

    def state(self, stage, **details):
        write(self.root / "job_state.json", dict(stage=stage, **details))

    def worker(self, adapter=None):
        from ..isolation.proxy import ProviderProxy

        c = self.config
        ref = inside(self.root, c["reference"])
        transcript = self.root / "source/transcript.txt"
        if digest(ref) != c["reference_sha256"] or digest(transcript) != c["transcript_sha256"]:
            raise ValueError("Conditioning source changed")
        if digest(c["classifier"]) != c["classifier_sha256"]:
            raise ValueError("Calibrated classifier changed")
        return ProviderProxy(
            "breeze",
            reference_audio=str(ref),
            reference_text=transcript.read_bytes().decode("utf-8"),
            strict_validation=True,
            drift_model_path=c["classifier"],
            accent_drift_threshold=c["accent_threshold"],
            segment_level_db=None,
            split_on=None,
            temperature=c.get("temperature"),
            adapter_path=str(adapter) if adapter else None,
        )

    def planned(self):
        path = self.root / "plan.json"
        if digest(path) != self.config["plan_sha256"]:
            raise ValueError("Plan changed")
        return read(path)

    def cancel(self):
        (self.root / "cancel").touch()

    def generate_dataset(self, *, attempt_offset=0):
        with lock(self.root):
            if (self.root / "dataset").exists():
                raise ValueError("Dataset already frozen")
            (self.root / "cancel").unlink(missing_ok=True)
            self.state("generating")
            try:
                with self.worker() as worker:
                    for row in self.planned():
                        if (self.root / "cancel").exists():
                            self.state("cancelled")
                            return
                        dest = self.root / "candidates" / row["sample_id"]
                        if dest.exists():
                            continue
                        with transaction(dest) as tmp:
                            for attempt in range(attempt_offset, attempt_offset + 3):
                                wave = tmp / f"attempt-{attempt}.wav"
                                evidence = worker.breeze_candidate(
                                    text=row["text"],
                                    instruction=row["instruction"],
                                    cfg_scale=row["cfg_scale"],
                                    job_id=row["sample_id"],
                                    job_seed=row["seed"],
                                    attempt=attempt,
                                    output=str(wave),
                                )
                                evidence["speaker_passed"] = bool(
                                    evidence["speaker_judged"]
                                    and evidence["similarity"] >= self.config["min_similarity"]
                                )
                                evidence["stt_passed"] &= transcript_matches(row["text"], evidence["transcript"])
                                evidence["rejection_reasons"] = [name for name in REQUIRED_CHECKS if not evidence[name]]
                                evidence["eligible"] = not evidence["rejection_reasons"]
                                evidence["attempt"] = attempt
                                write(tmp / f"attempt-{attempt}.json", evidence)
                                if evidence["eligible"]:
                                    break
                            wave.rename(tmp / "sample.wav")
                            write(tmp / "acceptance.json", evidence)
                self.state("review_pending")
            except Exception as exc:
                self.state("failed", error=str(exc))
                raise

    def review(self, sample_id, accepted, note, *, audio_sha256=None):
        with lock(self.root):
            if (self.root / "dataset").exists():
                raise ValueError("Dataset already frozen")
            if type(accepted) is not bool:
                raise ValueError("Supply an explicit review decision")
            if sample_id not in {r["sample_id"] for r in self.planned()}:
                raise ValueError("Unknown sample")
            folder = self.root / "candidates" / sample_id
            evidence = read(folder / "acceptance.json")
            if audio_sha256 is not None and audio_sha256 != evidence["audio_sha256"]:
                raise ValueError("Reload the candidate before reviewing changed audio")
            if accepted and not evidence["eligible"]:
                raise ValueError("Required QC failed")
            if digest(folder / "sample.wav") != evidence["audio_sha256"]:
                raise ValueError("Candidate audio changed")
            write(
                folder / "review.json",
                dict(
                    accepted=accepted,
                    note=note,
                    audio_sha256=evidence["audio_sha256"],
                    evidence_sha256=digest(folder / "acceptance.json"),
                ),
            )

    def freeze_dataset(self, *, level_loudness=False, clean_noise=False):
        from .audio_processing import process_audio

        with lock(self.root):
            dest = self.root / "dataset"
            if dest.exists():
                verify_bundle(dest)
                return dest
            with transaction(dest) as tmp, ExitStack() as workers:
                shutil.copytree(self.root / "source", tmp / "source")
                c = self.config
                reference = Path(c["reference"]).as_posix()
                if (
                    digest(tmp / reference) != c["reference_sha256"]
                    or digest(tmp / "source/transcript.txt") != c["transcript_sha256"]
                ):
                    raise ValueError("Reference changed")
                splits = {key: [] for key in ("train", "val", "test")}
                seconds = Counter()
                seen = set()
                signatures = []
                rejected = []
                processing_counts = {}
                validator = None
                (tmp / "samples").mkdir()
                for row in self.planned():
                    key = row["sample_id"]
                    folder = self.root / "candidates" / key
                    evidence = read(folder / "acceptance.json")
                    review = read(folder / "review.json") if (folder / "review.json").exists() else {}
                    if evidence["eligible"] and "accepted" not in review:
                        raise ValueError(f"Style and signal review required for {key}")
                    checksum = evidence["audio_sha256"]
                    if not (evidence["eligible"] and review.get("accepted")) or checksum in seen:
                        rejected.append(
                            dict(
                                sample_id=key, review=review, eligible=evidence["eligible"], duplicate=checksum in seen
                            )
                        )
                        continue
                    if digest(folder / "acceptance.json") != review["evidence_sha256"]:
                        raise ValueError(f"Reviewed evidence changed for {key}")
                    if checksum != review["audio_sha256"] or checksum != digest(folder / "sample.wav"):
                        raise ValueError(f"Reviewed audio changed for {key}")
                    signature = waveform_signature(folder / "sample.wav")
                    if repeated_take(signature, signatures):
                        rejected.append(dict(sample_id=key, duplicate=True, reason="near-identical waveform"))
                        continue
                    signatures.append(signature)
                    seen.add(checksum)
                    path = f"samples/{key}.wav"
                    source_audio = folder / "sample.wav"
                    audio_record = {"audio_sha256": checksum}
                    replacement, reports = process_audio(
                        source_audio, clean_noise=clean_noise, level_loudness=level_loudness
                    )
                    for name, report in reports.items():
                        processing_counts.setdefault(name, Counter())[report["status"]] += 1
                    audio_record.update(reports)
                    if replacement is None:
                        shutil.copyfile(source_audio, tmp / path)
                    else:
                        raw_audio = f"raw_samples/{key}.wav"
                        (tmp / raw_audio).parent.mkdir(exist_ok=True)
                        shutil.copyfile(source_audio, tmp / raw_audio)
                        (tmp / path).write_bytes(replacement)
                        if validator is None:
                            validator = workers.enter_context(self.worker())
                        processed = validator.breeze_validate_audio(path=str(tmp / path), text=row["text"])
                        processed["speaker_passed"] = bool(
                            processed["speaker_judged"] and processed["similarity"] >= c["min_similarity"]
                        )
                        failed = [name for name in REQUIRED_CHECKS if processed[name] is not True]
                        if failed:
                            raise ValueError(
                                f"Processed audio for {key} failed {', '.join(failed)}. "
                                "Adjust the processing options and freeze again."
                            )
                        audio_record.update(
                            audio_sha256=digest(tmp / path), raw_audio_path=raw_audio, raw_audio_sha256=checksum
                        )
                        evidence["processed_audio"] = dict(processed, audio_sha256=audio_record["audio_sha256"])
                    manifest = evidence.pop("manifest")
                    if manifest["model"]["revision"] != BASE or manifest["segmentation"] != [[row["text"]]]:
                        raise ValueError("Unexpected teacher or transcript")
                    for section in ("reference", "classifier"):
                        manifest[section].pop("path", None)
                    for section in ("initialization", "settings"):
                        manifest[section].pop("drift_model_path", None)
                        manifest[section][
                            "reference_audio" if section == "initialization" else "reference_audio_path"
                        ] = reference
                    generation = f"evidence/{key}.manifest.json"
                    acceptance = f"evidence/{key}.acceptance.json"
                    write(tmp / generation, manifest)
                    write(tmp / acceptance, dict(evidence, review=review))
                    splits[row["split"]].append(
                        dict(
                            row,
                            schema_version=1,
                            speaker_profile_id=c["voice_id"],
                            job_id=key,
                            job_seed=row["seed"],
                            teacher_revision=BASE,
                            teacher_model=manifest["model"]["repo"],
                            selected_attempt_seed=evidence["selected_attempt_seed"],
                            audio_path=path,
                            **audio_record,
                            reference_audio_path=reference,
                            reference_audio_sha256=c["reference_sha256"],
                            reference_text_path="source/transcript.txt",
                            reference_text_sha256=c["transcript_sha256"],
                            generation_manifest_path=generation,
                            acceptance_evidence_path=acceptance,
                            qc={
                                **{k: evidence[k] for k in REQUIRED_CHECKS},
                                "style_review": "accepted",
                                "accepted": True,
                            },
                        )
                    )
                    seconds[row["style_group"]] += evidence["seconds"]
                if not all(splits.values()) or sum(seconds.values()) < 60 * c["target_accepted_minutes"]:
                    raise ValueError("Insufficient accepted speech or empty split")
                for split, records in splits.items():
                    write_rows(tmp / f"{split}.jsonl", records)
                write_rows(tmp / "rejected.jsonl", rejected)
                write(
                    tmp / "dataset_manifest.json",
                    dict(
                        schema_version=1,
                        job_id=self.root.name,
                        consent_record=c["consent_record"],
                        voice_id=c["voice_id"],
                        seconds_by_style=seconds,
                        config_sha256=digest(self.root / "config.json"),
                        files={f.relative_to(tmp).as_posix(): digest(f) for f in tmp.rglob("*") if f.is_file()},
                        **processing_counts,
                    ),
                )
                verify_bundle(tmp)
            self.state("dataset_frozen")
            return dest

    def train(self, config, feasibility=False):
        from .training import train

        with lock(self.root):
            (self.root / "cancel").unlink(missing_ok=True)
            if (self.root / "evaluation/lock.json").exists():
                raise ValueError("Final evaluation has started")
            self.state("training")
            try:
                train(
                    self.root / "dataset",
                    self.root / ("feasibility" if feasibility else "runs"),
                    config,
                    feasibility,
                    self.root / "cancel",
                )
            except InterruptedError:
                self.state("cancelled")
                raise
            except Exception as exc:
                self.state("failed", error=str(exc))
                raise
            self.state("dataset_frozen" if feasibility else "trained")

    def evaluate(self):
        from .evaluation import evaluate

        return evaluate(self)

    def register_if_approved(self, approved=False):
        from .evaluation import register

        return register(self, approved, self.root.parent.parent / "models")
