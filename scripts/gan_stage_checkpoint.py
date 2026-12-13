"""Stop the unchanged exploratory trainer after a complete numbered checkpoint."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import sleep
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gan_v2_cycle import NETWORKS, checkpoint_complete
from scripts.gan_screened import model_checkpoint
from src.scene_generation.storage import assert_file, checksum, digest, publish, safe_id, stage_input, write_json


def train_to_checkpoint(args):
    base = ROOT / "results" / "gan_auto" / safe_id(args.study_id) / "training" / safe_id(args.run_id)
    model_name = "v2_color_full"
    model = base / "results" / "runs" / model_name / "checkpoints" / model_name
    if checkpoint_complete(model, args.until_epoch):
        raise FileExistsError(f"Epoch {args.until_epoch} already exists. Evaluate it or choose the next boundary.")
    if any(checkpoint_complete(model, epoch) for epoch in range(args.until_epoch+5, 51, 5)):
        raise ValueError("This run already passed the requested boundary")
    command = [sys.executable, "-u", str(ROOT / "scripts" / "gan_screened.py"), "--study-id", args.study_id,
               "train", "--style", "color", "--dataset-id", args.dataset_id, "--exploratory-admission-id", args.admission_id,
               "--benchmark-id", args.benchmark_id, "--run-id", args.run_id, "--limit", str(args.pairs),
               "--count", str(args.count), "--epochs", "25", "25"]
    with subprocess.Popen(command, cwd=ROOT, start_new_session=True) as child:
        try:
            while child.poll() is None and not checkpoint_complete(model, args.until_epoch):
                sleep(.25)
            if child.poll() is not None:
                raise RuntimeError(f"Trainer exited before the milestone pause (exit {child.returncode}); inspect its logs")
            frozen = {name: checksum(model / f"{args.until_epoch}_net_{name}.pth") for name in NETWORKS}
            os.killpg(child.pid, signal.SIGINT)
            returncode = child.wait()
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGINT)
                child.wait()
            raise
    if returncode not in (-signal.SIGINT, 128+signal.SIGINT):
        raise RuntimeError(f"Expected an intentional interrupt; received exit {returncode}. Inspect the training log.")
    for name, expected in frozen.items():
        assert_file(model / f"{args.until_epoch}_net_{name}.pth", expected)
    recipe, run, checkpoint = model_checkpoint(base, "color", args.until_epoch)
    receipt = run / "checkpoint-receipts" / str(args.until_epoch)
    if recipe["epochs"] != [25, 25] or recipe["save_every"] != 5 or "exploratory_admission" not in recipe:
        raise ValueError("The staged trainer did not publish the expected exploratory 25+25 recipe")
    if any(checkpoint_complete(model, epoch) for epoch in range(args.until_epoch+5, 51, 5)):
        raise RuntimeError("A later checkpoint completed before the pause. Retain it and inspect the run before resuming.")
    milestone = dict(epoch=args.until_epoch, checkpoint=str(checkpoint), network_sha256=frozen,
                     checkpoint_receipt_sha256=stage_input(receipt), recipe_sha256=stage_input(base / "recipe"),
                     requested_command=command, stop_method="intentional_process_group_SIGINT_after_complete_numbered_checkpoint",
                     resume_limitations="Network weights and scheduled epoch resume; optimizer and replay buffer restart")
    report = base / "milestones" / f"{args.until_epoch}-{uuid4().hex[:8]}"
    with publish(report, digest(milestone)) as stage:
        write_json(stage / "milestone.json", milestone)
    print(f"Paused after complete epoch {args.until_epoch}. See {report / 'milestone.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--dataset-id", default="balanced_v1")
    parser.add_argument("--admission-id", required=True)
    parser.add_argument("--benchmark-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pairs", type=int, default=126)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--until-epoch", type=int, required=True, choices=(5, 10))
    args = parser.parse_args()
    if os.name != "posix":
        parser.error("Milestone training uses the Linux DGX process-group and GPU guards")
    train_to_checkpoint(args)


if __name__ == "__main__":
    main()
