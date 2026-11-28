"""Listen to generated calibration takes and record human judgements locally."""

import hashlib
from pathlib import Path

from ..finetuning import BreezeFineTuneJob, DatasetPlan
from ..finetuning.planner import PILOT_TEXT, near, transcript_matches
from ..finetuning.storage import ROOT, digest, inside, lock, read, write

DECISIONS = ("Sounds right", "Needs another take")


def pilots(root):
    return sorted(
        str(path.parent.relative_to(root))
        for path in root.glob("*/*/summary.json")
        if (path.parent / "source.json").is_file()
    )


def take(folder, clip):
    items = read(folder / "summary.json")
    if clip not in {row["clip"] for row in items} or Path(clip).suffix != ".wav":
        raise ValueError("Select a clip from this pilot")
    path = inside(folder, clip)
    evidence = read(inside(folder, str(Path(clip).with_suffix(".json"))))
    audio = path.read_bytes()
    if hashlib.sha256(audio).hexdigest() != evidence["audio_sha256"]:
        raise ValueError("Clip changed since generation")
    return evidence, audio


def decisions(folder):
    path = folder / "listening-reviews.json"
    return read(path) if path.exists() else {}


def save(folder, clip, checksum, decision, note):
    if decision not in DECISIONS:
        raise ValueError("Choose a listening decision first")
    with lock(folder):
        evidence, _ = take(folder, clip)
        if evidence["audio_sha256"] != checksum:
            raise ValueError("The displayed take changed. Reload it before saving.")
        records = decisions(folder)
        records[clip] = dict(audio_sha256=checksum, decision=decision, note=note, automated_pass=evidence["eligible"])
        write(folder / "listening-reviews.json", records)


def failed_checks(evidence):
    checks = [
        ("Transcript", evidence["stt_passed"] and transcript_matches(evidence["text"], evidence["transcript"])),
        ("Accent", evidence["accent_passed"]),
        ("Speaker", evidence["speaker_judged"] and evidence["similarity"] >= 0.75),
        ("Signal", evidence["audio_passed"]),
    ]
    return [name for name, passed in checks if not passed]


def outcomes(folder):
    records = decisions(folder)
    counts = dict(keep=0, flagged=0, retake=0, pending=0)
    table = []
    for item in read(folder / "summary.json"):
        clip = item["clip"]
        evidence, _ = take(folder, clip)
        record = records.get(clip, {})
        if record and record["audio_sha256"] != evidence["audio_sha256"]:
            raise ValueError("A reviewed recording has changed")
        decision = record.get("decision")
        if decision is None:
            outcome = "pending"
        elif decision == DECISIONS[1]:
            outcome = "retake"
        elif evidence["eligible"]:
            outcome = "keep"
        else:
            outcome = "flagged"
        counts[outcome] += 1
        table.append(
            [clip, decision or "Pending", ", ".join(failed_checks(evidence)) or "Passed", record.get("note", "")]
        )
    return counts, table


def prepare_followup(folder, cfg, config=None):
    # Keep calibration utterances out of the new dataset and its held-out evaluation.
    with lock(folder):
        counts, _ = outcomes(folder)
        if counts["pending"]:
            raise ValueError("Finish the pilot review before preparing a batch")
        root = folder.parents[2]
        link = folder / "followup-job.json"
        if link.exists():
            return BreezeFineTuneJob(inside(root / "jobs", read(link)["job_id"]))
        items = read(folder / "summary.json")
        if cfg not in {row["cfg"] for row in items}:
            raise ValueError("Select a guidance setting covered by the pilot")
        source = read(folder / "source.json")
        from .config import load_config

        config = config or load_config()
        profile = config.voices[source["voice_profile"]["id"]]
        if (
            digest(profile.reference_audio) != source["source_sha256"]
            or profile.reference_text != source["voice_profile"]["reference_text"]
            or digest(source["classifier"]) != source["classifier_sha256"]
        ):
            raise ValueError("Pilot reference, transcript or classifier changed")
        evidence, _ = take(folder, items[0]["clip"])
        settings = evidence["manifest"]["settings"]
        spec = DatasetPlan(
            profile.id,
            source["consent"],
            source["classifier"],
            0.75,
            settings["accent_drift_threshold"],
            cfg_scale=cfg,
            temperature=settings.get("temperature"),
        )
        texts = [t for t in PILOT_TEXT if all(not near(t, r["text"]) for r in items)][:5]
        job = BreezeFineTuneJob.create(spec, texts, root, config)
        snapshot = dict(
            job_id=job.root.name,
            pilot=folder.name,
            review_sha256=digest(folder / "listening-reviews.json"),
            counts=counts,
            cfg=cfg,
        )
        write(job.root / "pilot.json", snapshot)
        write(link, snapshot)
        return job


def build(root=ROOT / "calibration", config=None, tabs=None, batch_dropdown=None, batch_choices=None):
    import gradio as gr

    def open_pilot(key):
        if key not in pilots(root):
            raise ValueError("Select an available pilot")
        return inside(root, key)

    def display(key, clip):
        folder = open_pilot(key)
        items = read(folder / "summary.json")
        records = decisions(folder)
        choices = [
            (f"{i}. {r['style'].capitalize()} · CFG {r['cfg']} · {r['text']}", r["clip"])
            for i, r in enumerate(items, 1)
        ]
        clip = clip or next((r["clip"] for r in items if r["clip"] not in records), items[0]["clip"])
        evidence, audio = take(folder, clip)
        record = records.get(clip, {})
        if record and record["audio_sha256"] != evidence["audio_sha256"]:
            raise ValueError("Saved review belongs to different audio")
        content = evidence["text"]
        heard = evidence["transcript"]
        direction = evidence["manifest"]["settings"]["instruction"]
        failed = ", ".join(failed_checks(evidence))
        result = "Passed" if evidence["eligible"] else f"Flagged · {failed or 'See generation evidence'}"
        return (
            gr.Dropdown(choices=choices, value=clip),
            audio,
            content,
            direction,
            heard,
            result,
            record.get("decision"),
            record.get("note", ""),
            f"{len(records)} of {len(items)} reviewed",
            (key, clip, evidence["audio_sha256"]),
        )

    def load_pilot(key):
        folder = open_pilot(key)
        source = read(folder / "source.json")
        audio = Path(source["voice_profile"]["reference_audio"]).read_bytes()
        if hashlib.sha256(audio).hexdigest() != source["source_sha256"]:
            raise ValueError("Source recording differs from the pilot reference")
        return (*display(key, None), audio)

    def store(key, selection, shown, decision, note):
        if not shown or (key, selection) != tuple(shown[:2]):
            raise gr.Error("Wait for the selected take to load")
        if decision not in DECISIONS:
            raise gr.Error("Choose a listening decision first")
        folder = open_pilot(key)
        save(folder, selection, shown[2], decision, note)
        return display(key, None)

    with gr.Tab("Pilot review", id="pilot-review") as tab:
        available = pilots(root)
        pilot = gr.Dropdown(choices=available, value=available[-1] if available else None, label="Pilot")
        with gr.Row():
            clip = gr.Dropdown(label="Take", choices=[], interactive=True)
            progress = gr.Textbox(label="Progress", interactive=False)
        with gr.Row():
            reference = gr.Audio(label="Original voice", interactive=False)
            audio = gr.Audio(label="Generated take", interactive=False)
        target = gr.Textbox(label="Expected words", interactive=False)
        direction = gr.Textbox(label="Requested delivery", interactive=False)
        with gr.Row():
            transcript = gr.Textbox(label="Automated transcript", interactive=False)
            qc = gr.Textbox(label="Automated checks", interactive=False)
        decision = gr.Radio(choices=DECISIONS, label="Listening decision", interactive=True)
        note = gr.Textbox(label="Listening notes", placeholder="Voice match, delivery, or words to revisit")
        button = gr.Button("Save and continue", variant="primary")
        shown = gr.State(None)
        outputs = [clip, audio, target, direction, transcript, qc, decision, note, progress, shown]

        def refresh(key):
            available = pilots(root)
            key = key if key in available else next(iter(reversed(available)), None)
            update = gr.Dropdown(choices=available, value=key)
            if key:
                return (update, *load_pilot(key))
            return (
                update,
                gr.Dropdown(choices=[], value=None),
                None,
                "",
                "",
                "",
                "",
                None,
                "",
                "No pilots available",
                None,
                None,
            )

        with gr.Accordion("Review results and next batch", open=True):
            totals = gr.Markdown()
            table = gr.Dataframe(
                headers=["Take", "Your decision", "Automated checks", "Listening notes"], interactive=False
            )
            gr.Markdown("The follow-up plans 30 clips across five sentences and six deliveries. "
                        "It supports a training preview and has one test sentence.")
            guidance = gr.Dropdown(label="Guidance for next batch (CFG)", choices=[], interactive=True)
            prepare = gr.Button("Prepare follow-up batch", interactive=False)
            next_status = gr.Markdown()

        def overview(key):
            if not key:
                return "", [], gr.Dropdown(choices=[], value=None), gr.Button(interactive=False), ""
            folder = open_pilot(key)
            counts, rows = outcomes(folder)
            scales = sorted({r["cfg"] for r in read(folder / "summary.json")})
            summary = (
                f"**{counts['keep']} passed both reviews** · {counts['flagged']} sounded right but were flagged · "
                f"{counts['retake']} requested retakes · {counts['pending']} awaiting review"
            )
            link = folder / "followup-job.json"
            job = read(link) if link.exists() else None
            if job:
                status = "Follow-up batch ready. Open it to generate the planned clips."
            elif counts["pending"]:
                status = f"Save a listening decision for the remaining {counts['pending']} takes to continue."
            else:
                status = "Choose the guidance setting you want to carry into the follow-up."
            return (
                summary,
                rows,
                gr.Dropdown(choices=scales, value=job["cfg"] if job else scales[0], interactive=not job),
                gr.Button(value="Open follow-up batch" if job else "Prepare follow-up batch",
                          interactive=bool(job) or not counts["pending"]),
                status,
            )

        def prepare_batch(key, cfg):
            folder = open_pilot(key)
            link = folder / "followup-job.json"
            already_prepared = link.exists()
            job = prepare_followup(folder, cfg, config)
            result = overview(key)
            if tabs is not None:
                switch = gr.Tabs(selected="voice-fine-tuning") if already_prepared else gr.skip()
                return (*result, switch, batch_choices(job.root.name))
            return result

        results = [totals, table, guidance, prepare, next_status]
        prepare_outputs = [*results, tabs, batch_dropdown] if tabs is not None else results
        prepare.click(prepare_batch, [pilot, guidance], prepare_outputs)
        tab.select(refresh, pilot, [pilot, *outputs, reference]).then(overview, pilot, results)
        pilot.input(load_pilot, pilot, [*outputs, reference]).then(overview, pilot, results)
        clip.input(display, [pilot, clip], outputs)
        button.click(store, [pilot, clip, shown, decision, note], outputs).then(overview, pilot, results)
