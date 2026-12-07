"""Run one named experiment: A, B, C_<generator>, or D."""
from __future__ import annotations

import argparse
from pathlib import Path

from common import get_logger, load_config
from train_detector import train


def run_experiment(cfg: dict, experiment: str) -> Path | None:
    log = get_logger("run_experiment", cfg)
    pool = cfg["_paths"]["processed"] / "serengeti" / "pool"
    train_day = pool / "train_day"
    if experiment == "A":
        dirs = [train_day]
    elif experiment == "B":
        dirs = [train_day, pool / "train_simnight"]
    elif experiment.startswith("C_"):
        generator = experiment.removeprefix("C_")
        dirs = [train_day, pool / f"train_synth_{generator}"]
    elif experiment == "D":
        dirs = [train_day, pool / "train_night"]
    else:
        raise ValueError(
            "Experiment must be A, B, C_<generator>, or D "
            "(for example C_cyclegan)"
        )
    weight = train(cfg, experiment, dirs)
    log.info("Experiment %s weight=%s", experiment, weight)
    return weight


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one named detector experiment")
    parser.add_argument("config")
    parser.add_argument("--experiment", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_experiment(cfg, args.experiment)


if __name__ == "__main__":
    main()
