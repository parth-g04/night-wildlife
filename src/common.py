"""Shared configuration, reproducibility, paths, and logging."""
from __future__ import annotations

import argparse
import logging
import os
import platform
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

for name, relative in (
    ("YOLO_CONFIG_DIR", ".cache/ultralytics"),
    ("MPLCONFIGDIR", ".cache/matplotlib"),
    ("HF_HOME", ".cache/huggingface"),
    ("HF_DATASETS_CACHE", ".cache/huggingface/datasets"),
    ("HF_HUB_CACHE", ".cache/huggingface/hub"),
):
    os.environ.setdefault(name, str(ROOT / relative))


def expand_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value))))


def resolve_repo_path(value: str | Path) -> Path:
    path = expand_path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def load_config(path: str | Path) -> dict:
    config_path = resolve_repo_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = config_path
    cfg["_root"] = ROOT
    paths = cfg.get("paths", {})
    cfg["_paths"] = {}
    for key, value in paths.items():
        path = expand_path(value)
        if not path.is_absolute():
            path = ROOT / path
        cfg["_paths"][key] = path.resolve()
    if "raw" not in cfg["_paths"]:
        cfg["_paths"]["raw"] = expand_path("~/shared_data/raw/serengeti").resolve()
    if "processed" not in cfg["_paths"]:
        cfg["_paths"]["processed"] = resolve_repo_path("data/processed")
    if "results" not in cfg["_paths"]:
        cfg["_paths"]["results"] = resolve_repo_path("results")
    for path in cfg["_paths"].values():
        path.mkdir(parents=True, exist_ok=True)
    for cache_value in (
        os.environ["YOLO_CONFIG_DIR"], os.environ["MPLCONFIGDIR"],
        os.environ["HF_HOME"], os.environ["HF_DATASETS_CACHE"], os.environ["HF_HUB_CACHE"],
    ):
        Path(cache_value).mkdir(parents=True, exist_ok=True)
    return cfg


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("config", help="YAML config path")
    return p


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_logger(name: str, cfg: dict) -> logging.Logger:
    log_dir = cfg["_paths"]["results"] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
        fh = logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def environment_info() -> dict:
    info = {"OS": platform.platform(), "Python": sys.version.split()[0]}
    try:
        import torch
        info.update({
            "Torch": torch.__version__,
            "CUDA available": torch.cuda.is_available(),
            "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        })
    except Exception as exc:
        info.update({"Torch": f"unavailable ({exc})", "CUDA available": False, "GPU": "None"})
    try:
        import ultralytics
        info["Ultralytics"] = ultralytics.__version__
    except Exception as exc:
        info["Ultralytics"] = f"unavailable ({exc})"
    return info


def main_config() -> dict:
    return load_config(parser("Pipeline stage").parse_args().config)
