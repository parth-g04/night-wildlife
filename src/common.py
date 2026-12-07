"""Shared configuration, reproducibility, paths, logging and environment info."""
from __future__ import annotations
import argparse, logging, os, platform, random, sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_DATASETS_CACHE", str(ROOT / ".cache" / "huggingface" / "datasets"))
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / ".cache" / "huggingface" / "hub"))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

def load_config(path):
    path = Path(path)
    if not path.is_absolute(): path = ROOT / path
    with path.open(encoding="utf-8") as f: cfg = yaml.safe_load(f)
    cfg["_config_path"] = path
    cfg["_root"] = ROOT
    cfg["_paths"] = {k: ROOT / v for k, v in cfg.get("paths", {}).items()}
    for p in cfg["_paths"].values(): p.mkdir(parents=True, exist_ok=True)
    return cfg

def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("config", help="YAML config path")
    return p

def seed_everything(seed=42):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError: pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    except ImportError: pass

def get_logger(name, cfg):
    log_dir = cfg["_paths"]["results"] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name); logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        sh = logging.StreamHandler(); sh.setFormatter(fmt); logger.addHandler(sh)
        fh = logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8"); fh.setFormatter(fmt); logger.addHandler(fh)
    return logger

def environment_info():
    info = {"OS": platform.platform(), "Python": sys.version.split()[0]}
    try:
        import torch
        info.update({"Torch": torch.__version__, "CUDA available": torch.cuda.is_available(),
                     "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"})
    except Exception as e: info.update({"Torch": f"unavailable ({e})", "CUDA available": False, "GPU": "None"})
    try:
        import ultralytics
        info["Ultralytics"] = ultralytics.__version__
    except Exception as e: info["Ultralytics"] = f"unavailable ({e})"
    return info

def main_config(): return load_config(parser("Pipeline stage").parse_args().config)
