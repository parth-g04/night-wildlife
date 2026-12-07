"""Evaluate trained models across named splits and append a metrics CSV."""
import argparse,csv
from pathlib import Path
from common import load_config,get_logger,parser

def evaluate(cfg, models, datasets):
    log=get_logger("evaluate",cfg); out=cfg["_paths"]["results"]/"metrics.csv"
    rows=[]
    for exp,weight in models.items():
        if not weight or not Path(weight).exists():
            log.warning("Skipping evaluations for %s: weights unavailable",exp); continue
        try:
            from ultralytics import YOLO
            model=YOLO(str(weight))
            for name, yamlpath in datasets.items():
                try:
                    m=model.val(data=str(yamlpath),imgsz=cfg["data"]["imgsz"],split="val",verbose=False)
                    box=m.box
                    rows.append({"experiment":exp,"eval_set":name,"mAP50":float(box.map50),"mAP50-95":float(box.map),"precision":float(box.mp),"recall":float(box.mr)})
                except Exception as e: log.warning("Evaluation %s/%s failed: %s",exp,name,e)
        except Exception as e: log.exception("Unable to load %s: %s",weight,e)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="",encoding="utf-8") as f:
        fields=["experiment","eval_set","mAP50","mAP50-95","precision","recall"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    return rows

def main():
    p=parser("Evaluate named validation sets");p.add_argument("--model",action="append",default=[],help="experiment=weights.pt");p.add_argument("--dataset",action="append",default=[],help="name=dataset.yaml");a=p.parse_args()
    cfg=load_config(a.config);models=dict(x.split("=",1) for x in a.model); datasets={k:Path(v) for k,v in (x.split("=",1) for x in a.dataset)};evaluate(cfg,models,datasets)
if __name__=="__main__":main()
