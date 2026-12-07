"""Train one named experiment with Ultralytics, retrying smaller batches on OOM."""
import argparse, shutil
from pathlib import Path
from common import load_config, get_logger, seed_everything, parser

def train(cfg, experiment, train_dirs):
    log=get_logger("train_"+experiment,cfg); seed_everything(cfg["seed"])
    try:
        from ultralytics import YOLO
    except Exception as e: log.error("Ultralytics unavailable: %s",e); return None
    base=cfg["train"]["batch"]
    for batch in (base, max(1,base//2), max(1,base//4), 1):
        try:
            data=cfg["_paths"]["processed"]/"training.yaml"
            manifest=cfg["_paths"]["processed"]/"train_images.txt"
            train_images=[]
            for directory in train_dirs:
                train_images.extend(sorted(p for p in directory.joinpath("images").glob("*") if p.is_file()))
            manifest.write_text("\n".join(p.resolve().as_posix() for p in train_images),encoding="utf-8")
            names=["animal"] if cfg.get("class_mode")=="animal" else ["species"]
            val_path=(train_dirs[0].parent/"val_day"/"images").resolve().as_posix()
            data.write_text(f"path: {cfg['_root'].as_posix()}\ntrain: {manifest.resolve().as_posix()}\nval: {val_path}\nnames: {names}\n",encoding="utf-8")
            model=YOLO(cfg["train"]["model"])
            model.train(data=str(data),epochs=cfg["train"]["epochs"],imgsz=cfg["data"]["imgsz"],batch=batch,seed=cfg["seed"],device=cfg["train"].get("device","auto"),project=str(cfg["_paths"]["results"]/"models"),name=experiment,exist_ok=True,verbose=False)
            weight=cfg["_paths"]["results"]/"models"/experiment/"weights"/"best.pt"
            log.info("Trained %s with batch=%d, weights=%s",experiment,batch,weight); return weight if weight.exists() else None
        except Exception as e:
            if "out of memory" in str(e).lower() and batch>1:
                log.warning("CUDA OOM at batch=%d; retrying smaller batch",batch); continue
            log.exception("Training %s failed: %s",experiment,e); return None
    return None

def main():
    a=parser("Train detector"); a.add_argument("--experiment",required=True); a.add_argument("--train-dirs",nargs="+",required=True); args=a.parse_args()
    cfg=load_config(args.config); train(cfg,args.experiment,[Path(x) for x in args.train_dirs])
if __name__=="__main__":main()
