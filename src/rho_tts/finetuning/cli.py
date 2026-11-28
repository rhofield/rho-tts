"""Local job operations and portable training command."""

import argparse
import json
from pathlib import Path

from .evaluation import protocol, score
from .job import BreezeFineTuneJob, DatasetPlan
from .planner import PILOT_TEXT
from .storage import ROOT, inside, read, verify_bundle
from .training import TrainConfig, train


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rho-tts")
    top = parser.add_subparsers(dest="group", required=True)
    ft = top.add_parser("finetune")
    ft.add_argument("--root", type=Path, default=ROOT)
    sub = ft.add_subparsers(dest="action", required=True)
    create = sub.add_parser("plan")
    create.add_argument("--voice", required=True)
    create.add_argument("--consent-record", required=True)
    create.add_argument("--classifier", required=True)
    create.add_argument("--min-similarity", required=True, type=float)
    create.add_argument("--accent-threshold", required=True, type=float)
    create.add_argument("--minutes", type=float, default=0)
    create.add_argument("--texts", type=Path, help="One target utterance per line")
    create.add_argument("--cfg-scale", type=float, default=4)
    create.add_argument("--expression-preset", choices=("matched", "balanced"), default="matched")
    create.add_argument("--seed", type=int, default=42)
    commands = {}
    for name in (
        "status",
        "generate",
        "review",
        "freeze",
        "export",
        "protocol",
        "train",
        "evaluate",
        "score",
        "register",
        "cancel",
    ):
        cmd = sub.add_parser(name)
        cmd.add_argument("job_id")
        commands[name] = cmd
    commands["generate"].add_argument("--resume", action="store_true", help="Generation always resumes unfinished rows")
    review = commands["review"]
    review.add_argument("--sample")
    review.add_argument("--decision", choices=["accept", "reject"])
    review.add_argument("--note", default="")
    commands["export"].add_argument("destination", type=Path)
    commands["protocol"].add_argument("settings", type=Path)
    commands["score"].add_argument("rating_files", type=Path, nargs="+")
    commands["register"].add_argument("--approve", action="store_true")
    remote = sub.add_parser("train-bundle")
    remote.add_argument("dataset", type=Path)
    remote.add_argument("run_root", type=Path)
    for cmd in (remote, commands["train"]):
        cmd.add_argument("--trainer", type=Path, required=True)
        cmd.add_argument("--python", type=Path, required=True)
        cmd.add_argument("--model", type=Path, required=True)
        cmd.add_argument("--rank", type=int, default=8)
        cmd.add_argument("--steps", type=int, default=100)
        cmd.add_argument("--save-every", type=int, default=10)
        cmd.add_argument("--probe-steps", type=int, default=30)
        cmd.add_argument("--minimum-gap", type=float, default=0.001)
        cmd.add_argument("--feasibility", action="store_true")
    spike = sub.add_parser("spike")
    for name in ("trainer", "python", "model", "train-manifest", "validation-manifest", "output"):
        spike.add_argument("--" + name, type=Path, required=True)
    spike.add_argument("--unseen-text", required=True)
    spike.add_argument("--consent-record", required=True)
    args = parser.parse_args(argv)
    if args.action == "spike":
        from .training import feasibility_spike

        feasibility_spike(
            TrainConfig(args.trainer, args.python, args.model),
            args.train_manifest,
            args.validation_manifest,
            args.unseen_text,
            args.output,
            args.consent_record,
        )
        return
    action = args.action
    if action == "plan":
        spec = DatasetPlan(
            args.voice,
            args.consent_record,
            args.classifier,
            args.min_similarity,
            args.accent_threshold,
            args.minutes,
            args.cfg_scale,
            args.seed,
            args.expression_preset,
        )
        job = BreezeFineTuneJob.create(
            spec, args.texts.read_text().splitlines() if args.texts else PILOT_TEXT, args.root
        )
        print(job.root.name)
        return
    if action in ("train", "train-bundle"):
        config = TrainConfig(
            args.trainer,
            args.python,
            args.model,
            args.rank,
            args.steps,
            args.save_every,
            probe_steps=args.probe_steps,
            minimum_gap=args.minimum_gap,
        )
        if action == "train-bundle":
            train(args.dataset, args.run_root, config, args.feasibility)
            return
    if Path(args.job_id).name != args.job_id:
        parser.error("Invalid job ID")
    job = BreezeFineTuneJob(inside(args.root / "jobs", args.job_id))
    if action == "generate":
        job.generate_dataset()
    elif action == "review":
        if args.sample and args.decision:
            job.review(args.sample, args.decision == "accept", args.note)
        elif args.sample or args.decision:
            parser.error("Supply both --sample and --decision")
        else:
            for row in job.planned():
                folder = job.root / "candidates" / row["sample_id"]
                if (folder / "acceptance.json").exists():
                    evidence = read(folder / "acceptance.json")
                    print(
                        json.dumps(
                            dict(
                                row,
                                audio=str(folder / "sample.wav"),
                                eligible=evidence["eligible"],
                                review=read(folder / "review.json") if (folder / "review.json").exists() else None,
                            )
                        )
                    )
    elif action == "freeze":
        print(job.freeze_dataset())
    elif action == "export":
        import shutil

        from .storage import transaction

        src = job.freeze_dataset()
        with transaction(args.destination) as dest:
            shutil.copytree(src, dest / "dataset")
            if (job.root / "protocol/protocol.json").exists():
                (dest / "protocol").mkdir()
                shutil.copyfile(job.root / "protocol/protocol.json", dest / "protocol/protocol.json")
            verify_bundle(dest / "dataset")
    elif action == "protocol":
        protocol(job, **read(args.settings))
    elif action == "train":
        job.train(config, args.feasibility)
    elif action == "evaluate":
        print(job.evaluate())
    elif action == "score":
        print(json.dumps(score(job, args.rating_files), indent=2))
    elif action == "register":
        from ..ui.config import load_config, save_config
        from ..ui.finetuning import add_registered_model

        path = job.register_if_approved(args.approve)
        config = load_config()
        add_registered_model(config, job, path)
        save_config(config)
        print(path)
    elif action == "cancel":
        job.cancel()
    else:
        print(json.dumps(read(job.root / "job_state.json"), indent=2))


if __name__ == "__main__":
    main()
