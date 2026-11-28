"""Exercise the local workflow without speaker data, weights or a GPU."""

import csv
import shutil
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from rho_tts.finetuning import BreezeFineTuneJob, DatasetPlan
from rho_tts.finetuning.evaluation import evaluate, identity, protocol, register, score, wer
from rho_tts.finetuning.planner import PILOT_TEXT, plan
from rho_tts.finetuning.storage import BASE, digest, inside, lock, read, rows, verify_bundle, write
from rho_tts.finetuning.training import export_rows, resume_checkpoint


class FixtureWorker:
    def __init__(self, adapter=None):
        self.arm = read(adapter / "model_manifest.json")["arm"] if adapter else "A"
        self.sha = digest(adapter / "adapter.safetensors") if adapter else None
        self.manifest_sha = digest(adapter / "model_manifest.json") if adapter else None

    def breeze_validate_audio(self, path, text):
        return dict(
            speaker_judged=True,
            similarity=0.92,
            audio_passed=True,
            stt_passed=True,
            accent_passed=True,
            transcript=text,
        )

    def breeze_candidate(self, **request):
        text = request["text"]
        path = Path(request["output"])
        seed = int(request["job_id"][:8], 16)
        signal = np.random.default_rng(seed).uniform(-0.1, 0.1, 100)
        sf.write(path, signal, 24000, subtype="FLOAT")
        return dict(
            text=text,
            selected_attempt_seed=seed,
            seconds=2,
            inference_seconds=0.1,
            audio_sha256=digest(path),
            **self.breeze_validate_audio(path, text),
            manifest=dict(
                model=dict(
                    repo="BreezeBlue/Breeze-TTS-2",
                    revision=BASE,
                    adapter_sha256=self.sha,
                    adapter_manifest_sha256=self.manifest_sha,
                ),
                segmentation=[[text]],
                reference={},
                classifier={},
                settings={},
                initialization={},
            ),
        )


@pytest.fixture
def job(tmp_path, monkeypatch):
    audio = tmp_path / "ref.wav"
    sf.write(audio, np.zeros(100), 24000)
    classifier = tmp_path / "classifier"
    classifier.write_text("fixture only")
    config = SimpleNamespace(
        voices={"voice": SimpleNamespace(reference_audio=audio, reference_text="Fixture reference.")}
    )
    spec = DatasetPlan("voice", "fixture usage permitted", str(classifier), 0.8, 0.15)
    job = BreezeFineTuneJob.create(spec, PILOT_TEXT[:10], tmp_path, config)
    monkeypatch.setattr(job, "worker", lambda adapter=None: nullcontext(FixtureWorker(adapter)))
    return job


def test_studio_angry_batch_validates_blank_fields_and_creates_plan(tmp_path, monkeypatch):
    gr = pytest.importorskip("gradio")
    from rho_tts.ui import finetuning

    audio = tmp_path / "reference.wav"
    sf.write(audio, np.zeros(100), 24000)
    voice = SimpleNamespace(id="voice", name="Fixture", reference_audio=audio, reference_text="Fixture reference.")
    state = SimpleNamespace(config=SimpleNamespace(voices={voice.id: voice}), invalidate_tts=lambda: None)
    monkeypatch.setattr(finetuning, "ROOT", tmp_path)
    monkeypatch.setattr(finetuning, "training_defaults", lambda: ("", "", ""))
    with gr.Blocks(analytics_enabled=False) as studio:
        finetuning.build(state)

    create_button = next(block for block in studio.blocks.values() if getattr(block, "value", None) == "Create batch")
    create = next(fn for fn in studio.fns.values() if (create_button._id, "click") in fn.targets)
    deliveries = next(field for field in create.inputs if getattr(field, "label", None) == "Deliveries to generate")
    preview = next(fn for fn in studio.fns.values() if (deliveries._id, "change") in fn.targets)
    fields = [field.value for field in create.inputs]
    fields[:5] = [voice.id, None, None, 0.8, 0.15]
    fields[create.inputs.index(deliveries)] = ["angry"]

    def submit(event):
        return event.fn(*(component.preprocess(value) for component, value in zip(event.inputs, fields)))

    with pytest.raises(gr.Error, match="calibrated accent classifier"):
        submit(create)
    summary = submit(preview)
    assert "angry 4" in summary
    assert "speaker permission" in summary
    assert "calibrated classifier file" in summary

    classifier = tmp_path / "classifier"
    classifier.write_text("fixture only")
    fields[2] = f"  {classifier}  "
    with pytest.raises(gr.Error, match="Record explicit permission"):
        submit(create)

    fields[1] = "Fixture usage permitted"
    batch, _ = submit(create)
    job = BreezeFineTuneJob(tmp_path / "jobs" / batch.value)
    assert job.config["classifier"] == str(classifier)
    assert len(job.planned()) == len(PILOT_TEXT)
    assert {row["style_group"] for row in job.planned()} == {"angry"}

    monkeypatch.setattr(BreezeFineTuneJob, "worker", lambda self: nullcontext(FixtureWorker()))
    generate_button = next(
        block for block in studio.blocks.values() if getattr(block, "value", None) == "Generate clips"
    )
    generate = next(fn for fn in studio.fns.values() if (generate_button._id, "click") in fn.targets)
    generate.fn(batch.value)
    assert len(list((job.root / "candidates").glob("*/sample.wav"))) == len(PILOT_TEXT)
    sample_dd = next(block for block in studio.blocks.values() if getattr(block, "label", None) == "Candidate")
    show = next(fn for fn in studio.fns.values() if (sample_dd._id, "change") in fn.targets and len(fn.outputs) == 10)
    accept_btn = next(
        block for block in studio.blocks.values() if getattr(block, "value", None) == "Accept and next"
    )
    accept = next(fn for fn in studio.fns.values() if (accept_btn._id, "click") in fn.targets)
    first, second = [row["sample_id"] for row in job.planned()[:2]]
    shown = show.fn(batch.value, first)[-1]
    with pytest.raises(gr.Error, match="Wait for the selected clip"):
        accept.fn(batch.value, second, shown, "fixture")
    accept.fn(batch.value, first, shown, "fixture")
    assert read(job.root / "candidates" / first / "review.json")["accepted"]
    assert not (job.root / "candidates" / second / "review.json").exists()


def freeze(job):
    job.generate_dataset()
    first = job.planned()[0]["sample_id"]
    wave = job.root / "candidates" / first / "sample.wav"
    modified = wave.stat().st_mtime_ns
    job.generate_dataset()
    assert wave.stat().st_mtime_ns == modified
    with pytest.raises(ValueError, match="review required"):
        job.freeze_dataset()
    for row in job.planned():
        job.review(row["sample_id"], True, "fixture")
    return job.freeze_dataset()


def test_studio_levels_reviewed_audio_at_freeze(job, monkeypatch):
    gr = pytest.importorskip("gradio")
    from rho_tts.ui import finetuning

    job.generate_dataset()
    sample = job.planned()[0]["sample_id"]
    folder = job.root / "candidates" / sample
    source = folder / "sample.wav"
    rate = 24000
    time = np.arange(9 * rate) / rate
    envelope = np.interp(time, [0, 1.5, 2.5, 6.5, 7.5, 9], [0.25, 0.25, 0.1, 0.1, 0.04, 0.04])
    sample_audio = envelope * np.sin(2 * np.pi * 140 * time)
    sample_audio[4 * rate : 5 * rate] = np.random.default_rng(7).normal(0, 0.001, rate)
    sf.write(source, sample_audio, rate, subtype="FLOAT")
    original_hash = digest(source)
    acceptance = read(folder / "acceptance.json")
    write(folder / "acceptance.json", dict(acceptance, audio_sha256=original_hash, seconds=9))
    for row in job.planned():
        job.review(row["sample_id"], True, "fixture")

    monkeypatch.setattr(finetuning, "ROOT", job.root.parents[1])
    monkeypatch.setattr(finetuning, "training_defaults", lambda: ("", "", ""))
    with gr.Blocks(analytics_enabled=False) as studio:
        finetuning.build(SimpleNamespace(config=SimpleNamespace(voices={}), invalidate_tts=lambda: None))
    checkbox = next(
        block
        for block in studio.blocks.values()
        if getattr(block, "label", None) == "Apply loudness leveling when freezing"
    )
    preview = next(fn for fn in studio.fns.values() if (checkbox._id, "change") in fn.targets)
    audio, status = preview.fn(job.root.name, sample, True, True)
    assert audio.visible and "Opening" in status and "Ending" in status
    assert "Quiet-noise reduction applied" in status
    freeze_button = next(block for block in studio.blocks.values() if getattr(block, "value", None) == "Freeze dataset")
    submit = next(fn for fn in studio.fns.values() if (freeze_button._id, "click") in fn.targets)
    assert checkbox in submit.inputs and checkbox.value is False

    class FailedProcessedCheck(FixtureWorker):
        def breeze_validate_audio(self, path, text):
            return dict(super().breeze_validate_audio(path, text), stt_passed=False)

    with monkeypatch.context() as processing:
        processing.setattr(job.__class__, "worker", lambda self: nullcontext(FailedProcessedCheck()))
        with pytest.raises(gr.Error, match="Processed audio.*stt_passed"):
            submit.fn(job.root.name, True, True)
    assert not (job.root / "dataset").exists()
    monkeypatch.setattr(job.__class__, "worker", lambda self: nullcontext(FixtureWorker()))
    submit.fn(job.root.name, True, True)

    dataset = job.root / "dataset"
    manifest = verify_bundle(dataset)
    assert manifest["loudness_leveling"] == {"applied": 1, "unmeasurable": len(job.planned()) - 1}
    assert manifest["noise_cleanup"] == {"applied": 1, "no_safe_pause": len(job.planned()) - 1}
    item = next(r for r in rows(dataset / f"{job.planned()[0]['split']}.jsonl") if r["sample_id"] == sample)
    leveling = item["loudness_leveling"]
    assert max(abs(value) for value in leveling["before_db"]) > 5
    assert max(abs(value) for value in leveling["after_db"]) <= 5
    assert max(abs(value) for value in leveling["gain_db"]) <= 6
    assert digest(source) == digest(dataset / item["raw_audio_path"]) == original_hash
    assert digest(dataset / item["audio_path"]) == item["audio_sha256"] != original_hash
    accepted = read(dataset / item["acceptance_evidence_path"])
    assert accepted["processed_audio"]["audio_sha256"] == item["audio_sha256"]
    assert sf.info(dataset / item["audio_path"]).frames == sf.info(source).frames
    with pytest.raises(ValueError, match="overlaps training or conditioning"):
        protocol(job, "resemblance", 0.1, 0.04, 0.2, 0.2, 0.7, 2, 2, [1], holdout=source)


def test_frozen_bundle_relocates_and_controls_match(job, tmp_path):
    dataset = freeze(job)
    copy = tmp_path / "moved"
    shutil.copytree(dataset, copy)
    job.root.rename(tmp_path / "unavailable")
    verify_bundle(copy)
    arms = {}
    for arm in ("B", "C"):
        out = tmp_path / arm
        out.mkdir()
        export_rows(copy, out, arm)
        arms[arm] = rows(out / "train.jsonl")
    assert any(b["instruction"] != c["instruction"] for b, c in zip(arms["B"], arms["C"]))
    for b, c in zip(arms["B"], arms["C"]):
        assert {k: v for k, v in b.items() if k != "instruction"} == {k: v for k, v in c.items() if k != "instruction"}
        assert Path(b["reference_audio"]).is_file()
    Path(arms["B"][0]["audio"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_bundle(copy)


@pytest.mark.parametrize(
    ("benefit", "listener_count", "bad_audio", "expected"),
    [(0, 2, False, "fail"), (1, 2, False, "pass"), (1, 1, False, "inconclusive"), (1, 2, True, "fail")],
)
def test_locked_promotion_and_fallback(job, monkeypatch, benefit, listener_count, bad_audio, expected):
    dataset = freeze(job)
    protocol(job, "adherence", 0.1, 0.04, 0.2, 0.2, 0.7, 2, 2, [1])
    write(job.root / "runs/inputs.json", dict(protocol=digest(job.root / "protocol/protocol.json")))
    for arm in ("B", "C"):
        model = job.root / "runs" / arm / "model"
        model.mkdir(parents=True)
        (model / "adapter.safetensors").write_text(arm)
        write(
            model / "model_manifest.json",
            dict(
                arm=arm,
                base_revision=BASE,
                adapter_sha256=digest(model / "adapter.safetensors"),
                dataset_sha256=digest(dataset / "dataset_manifest.json"),
            ),
        )
    if bad_audio:
        class ClippedAdapter(FixtureWorker):
            def breeze_validate_audio(self, path, text):
                evidence = super().breeze_validate_audio(path, text)
                return dict(evidence, audio_passed=self.arm != "C")

        monkeypatch.setattr(job, "worker", lambda adapter=None: nullcontext(ClippedAdapter(adapter)))
    pack = evaluate(job)
    assert sorted(read(job.root / "evaluation/lock.json")["arms"]) == ["A", "B", "C"]
    files = []
    key = read(job.root / "evaluation/private-key.json")
    for listener in ("first", "second")[:listener_count]:
        path = job.root / f"{listener}.csv"
        with (pack / "ratings.csv").open() as template, path.open("w") as out:
            reader = csv.DictReader(template)
            writer = csv.DictWriter(out, reader.fieldnames)
            writer.writeheader()
            for row in reader:
                writer.writerow(
                    dict(
                        row, listener=listener, adherence=4 + benefit * (key[row["clip"]]["arm"] == "C"), naturalness=4
                    )
                )
        files.append(path)
    result = score(job, files)
    assert result["decision"] == expected
    assert bool(result["arms"]["C"]["invalid_audio"]) == bad_audio
    if expected == "pass":
        with pytest.raises(ValueError, match="approval"):
            job.register_if_approved(False)
        target = job.register_if_approved(True)
        assert digest(target / "adapter.safetensors") == digest(job.root / "runs/C/model/adapter.safetensors")
        assert job.register_if_approved(True) == target
        manifest_path = target / "model_manifest.json"
        write(manifest_path, dict(read(manifest_path), alpha=999))
        with pytest.raises(ValueError, match="Existing registry entry differs"):
            job.register_if_approved(True)
    else:
        with pytest.raises(ValueError, match="passing"):
            register(job, True)
    with pytest.raises(ValueError, match="identity"):
        identity({"manifest": {"model": {"revision": BASE, "adapter_sha256": None}}}, "expected")


def test_required_consent_and_path_containment(tmp_path):
    with pytest.raises(ValueError, match="permission"):
        BreezeFineTuneJob.create(DatasetPlan("v", "", "", 0.9, 0.1), root=tmp_path)
    with pytest.raises(ValueError):
        inside(tmp_path, "../ref.wav")
    assert wer("The train arrived", "the bus arrived early") == pytest.approx(2 / 3)


def test_saved_adapter_applies_expected_weight_delta(tmp_path):
    import hashlib

    import torch
    from safetensors.torch import save_file

    from rho_tts.finetuning.adapter import apply

    model = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False))
    original = model[0].weight.detach().clone()
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"consented fixture identity")
    adapter = tmp_path / "adapter.safetensors"
    save_file({"0.lora_A": torch.ones(1, 3), "0.lora_B": torch.ones(2, 1)}, str(adapter))
    sha = digest(adapter)
    write(
        tmp_path / "model_manifest.json",
        dict(
            schema_version=1,
            base_revision=BASE,
            reference_sha256=digest(ref),
            reference_text_sha256=hashlib.sha256(b"Exact words").hexdigest(),
            adapter_sha256=sha,
            rank=1,
            alpha=2,
            target_modules=["0"],
        ),
    )
    with pytest.raises(ValueError, match="revision"):
        apply(model, tmp_path, "another-revision", ref, "Exact words")
    assert apply(model, tmp_path, BASE, ref, "Exact words") == (sha, digest(tmp_path / "model_manifest.json"))
    torch.testing.assert_close(model[0].weight, original + 2)


def test_cancel_and_resume_generation(job, monkeypatch):
    class CancelAfterOne(FixtureWorker):
        def breeze_candidate(self, **request):
            evidence = super().breeze_candidate(**request)
            job.cancel()
            return evidence

    monkeypatch.setattr(job, "worker", lambda adapter=None: nullcontext(CancelAfterOne()))
    job.generate_dataset()
    assert read(job.root / "job_state.json")["stage"] == "cancelled"
    first = next((job.root / "candidates").iterdir())
    mtime = (first / "sample.wav").stat().st_mtime_ns
    monkeypatch.setattr(job, "worker", lambda adapter=None: nullcontext(FixtureWorker()))
    job.generate_dataset()
    assert read(job.root / "job_state.json")["stage"] == "review_pending"
    assert (first / "sample.wav").stat().st_mtime_ns == mtime


def test_studio_running_stage_requires_live_lock(job):
    from rho_tts.ui.finetuning import batch_stage

    job.state("generating")
    with lock(job.root):
        assert batch_stage(job, "generating") == "generating"
    assert batch_stage(job, "generating") == "interrupted"


def test_resume_archives_interrupted_checkpoint(tmp_path):
    assert resume_checkpoint(tmp_path) is None
    complete = tmp_path / "checkpoint-step-000010"
    partial = tmp_path / "checkpoint-step-000020.partial"
    write(complete / "checkpoint-receipt.json", {"step": 10})
    write(partial / "trainer-state.json", {"step": 20})
    assert resume_checkpoint(tmp_path) == complete
    assert not partial.exists()
    archive, = tmp_path.glob("interrupted-checkpoints-*")
    assert read(archive / partial.name / "trainer-state.json") == {"step": 20}
    assert resume_checkpoint(tmp_path) == complete


@pytest.mark.parametrize("coverage", ["matched", "balanced"])
def test_batch_deliveries_and_guidance(coverage):
    selected = {"angry": 3.5, "calm": 2.0}
    rows = list(plan(PILOT_TEXT, "", expression_preset=coverage, style_cfg=selected))
    assert {row["style_group"] for row in rows} == set(selected)
    assert all(row["cfg_scale"] == selected[row["style_group"]] for row in rows)
    for style in selected:
        prompts = {row["instruction"] for row in rows if row["style_group"] == style}
        assert len(prompts) == 2  # Separate training and held-out instructions.
    if coverage == "matched":
        assert len(rows) == len(PILOT_TEXT) * len(selected)
    with pytest.raises(ValueError, match="at least one"):
        list(plan(PILOT_TEXT, "", style_cfg={}))
