"""Run the PC pipeline from scratch and emit the same final report to disk and stdout."""
from __future__ import annotations
import csv,json,os,subprocess,sys,time,traceback
from pathlib import Path
from common import main_config,get_logger,seed_everything,environment_info
from download_data import download_cct,download_ena
from prepare_data import process
from train_detector import train
from evaluate import evaluate

def run():
    cfg=main_config(); seed_everything(cfg["seed"]); log=get_logger("run_all",cfg)
    results=cfg["_paths"]["results"]; results.mkdir(parents=True,exist_ok=True)
    commands=[
        "python -m venv .venv",
        ".\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt",
        "python -m compileall -q src",
        "git init; git add configs src requirements.txt .gitignore README.md results/.gitkeep; git commit -m \"Build night wildlife detection research pipeline\"",
        "python src/run_all.py configs/pc.yaml (CCT metadata/images, then ENA24, prepare, analyze, train A/B/D, evaluate, chart, report)",
    ]
    info=environment_info(); errors=[]; timings={}
    def stage(name,fn):
        t=time.time()
        try: value=fn()
        except Exception as e: errors.append(f"{name}: {type(e).__name__}: {e}");log.exception("Stage %s failed",name);value=None
        timings[name]=time.time()-t;return value
    stage("CCT download",lambda:download_cct(cfg,log))
    stage("ENA24 download",lambda:download_ena(cfg,log))
    processed=stage("prepare and split",lambda:process(cfg,log)) or {"cct":[],"ena24":[],"stats":{}}
    stage("analysis and sample grids",lambda:subprocess.run([sys.executable,"src/analyze_data.py",str(cfg["_config_path"])],cwd=cfg["_root"],check=False))
    p=cfg["_paths"]["processed"]/"cct"
    train_day=p/"train_day"; train_night=p/"train_night"
    # Experiment B duplicates only day-training images with seeded synthetic night appearance.
    simroot=p/"train_day_sim"
    if train_day.joinpath("images").exists():
        from PIL import Image
        from augment_night import simulate_night
        simroot.joinpath("images").mkdir(parents=True,exist_ok=True);simroot.joinpath("labels").mkdir(parents=True,exist_ok=True)
        for i,img in enumerate(sorted((train_day/"images").glob("*"))):
            dest=simroot/"images"/img.name
            if not dest.exists(): simulate_night(Image.open(img),cfg["seed"]+i).save(dest)
            label=train_day/"labels"/(img.stem+".txt")
            if label.exists(): (simroot/"labels"/label.name).write_bytes(label.read_bytes())
    models={}
    for exp,dirs in (("exp_A_day",[train_day]),("exp_B_day_simnight",[train_day,simroot]),("exp_D_day_realnight",[train_day,train_night])):
        if not train_day.joinpath("images").exists() or not any(train_day.joinpath("images").glob("*")):
            errors.append(f"{exp}: skipped; no CCT train_day images");continue
        weight=stage("train "+exp,lambda e=exp,d=dirs:train(cfg,e,d))
        models[exp]=weight
    # Each named split has a YOLO dataset descriptor; test uses test as val for comparable metric interface.
    datasets={}
    for ds,sets in (("cct",("val_day","val_night")),("ena24",("test","test_sim_night"))):
        for split in sets:
            base=cfg["_paths"]["processed"]/ds/split
            if (base/"images").exists() and any((base/"images").glob("*")):
                y=base/"dataset.yaml"
                y.write_text(f"path: {base.as_posix()}\nval: images\nnames: ['animal']\n",encoding="utf-8")
                datasets[split]=y
    stage("evaluation",lambda:evaluate(cfg,models,datasets))
    # Plot available metric rows. Empty metrics is explicitly represented by an empty plot.
    def plot():
        f=results/"metrics.csv"
        try:
            import matplotlib.pyplot as plt
            import pandas as pd
            if f.exists() and f.stat().st_size>20:
                df=pd.read_csv(f)
                if len(df):
                    ax=df.pivot(index="eval_set",columns="experiment",values="mAP50").plot(kind="bar",figsize=(10,5));ax.set_ylabel("mAP50");ax.set_title("Wildlife detector comparison");ax.figure.tight_layout();ax.figure.savefig(results/"map_comparison.png",dpi=160);plt.close(ax.figure);return
            plt.figure(figsize=(8,4));plt.title("mAP50 comparison (no trained model metrics available)");plt.text(.5,.5,"No evaluation rows",ha="center");plt.axis("off");plt.savefig(results/"map_comparison.png",dpi=160);plt.close()
        except ImportError:
            from PIL import Image,ImageDraw
            canvas=Image.new("RGB",(960,480),(250,250,250));ImageDraw.Draw(canvas).text((30,30),"mAP50 comparison\nNo evaluation rows: model/data dependencies unavailable",fill=(30,30,30));canvas.save(results/"map_comparison.png")
    stage("metrics chart",plot)
    report=build_report(cfg,info,commands,timings,processed,errors,models)
    (cfg["_root"]/"REPORT.md").write_text(report,encoding="utf-8")
    print(report)
    return report

def build_report(cfg,info,commands,timings,processed,errors,models):
    root=cfg["_root"]
    tree=[]
    for p in sorted(root.rglob("*")):
        if any(x in p.parts for x in (".git",".venv","venv","__pycache__","data")): continue
        if p.is_file(): tree.append(str(p.relative_to(root)))
    lines=["# Research Pipeline Run Report","","## 1. Environment info","",*([f"- **{k}:** {v}" for k,v in info.items()]),"","## 2. Commands and runtime","", "Commands: "+"; ".join(commands),"", "Stages:"]
    lines += [f"- {k}: {v:.1f} seconds" for k,v in timings.items()]
    lines += [f"- Total runtime: {sum(timings.values()):.1f} seconds","","## 3. Final file tree","", *([f"- `{x}`" for x in tree] or ["- (no files)"]), "- `REPORT.md` (this report)","","## 4. Dataset details","",f"- CCT downloaded/processed: {len(processed.get('cct',[]))} images.",f"- ENA24 downloaded/processed: {len(processed.get('ena24',[]))} images.",f"- CCT box counts: {sum(r.get('boxes',0) for r in processed.get('cct',[]))}; ENA24 box counts: {sum(r.get('boxes',0) for r in processed.get('ena24',[]))}.",f"- Boxes removed for invalid or degenerate geometry: {processed.get('stats',{}).get('removed','unknown')}; normalized-label validation uses assertions before files are retained.","- CCT source: https://lila.science/datasets/caltech-camera-traps; bounding-box annotation JSON from LILA's official storage link; images requested individually from the Source Cooperative S3-compatible mirror, with Azure Blob as the alternate route.","- ENA24 source: https://huggingface.co/datasets/davanstrien/ena24-detection via `datasets.load_dataset`.","- Day/night tags prefer CCT `date_captured` timestamps when parseable: day from 06:00 to 17:59 local timestamp hour; night otherwise. When no timestamp exists (including ENA24), use mean RGB brightness < 70 OR mean HSV saturation < 12 on an 8-bit scale. `tag_method` is saved per image in meta.csv.","- Split method: camera location if present, otherwise sequence id, otherwise image id; groups shuffled deterministically (seed 42), with group holdout for 20% validation. ENA24 is the test set and a simulated-night copy.","- Split counts: see `data/processed/cct/meta.csv` and `data/processed/ena24/meta.csv`; missing split directories mean that split had no retained images.","","## 5. PC config values actually used","", "```yaml",cfg["_config_path"].read_text(encoding="utf-8").strip(),"```","","## 6. Metrics","","| Experiment | Eval set | mAP50 | mAP50-95 | Precision | Recall |","|---|---|---:|---:|---:|---:|"]
    mf=root/"results"/"metrics.csv"
    if mf.exists():
        rows=list(csv.DictReader(mf.open(encoding="utf-8")))
        lines += [f"| {r['experiment']} | {r['eval_set']} | {r['mAP50']} | {r['mAP50-95']} | {r['precision']} | {r['recall']} |" for r in rows] or ["| No model metrics (data/training unavailable) | — | — | — | — | — |"]
    else: lines.append("| No model metrics available | — | — | — | — | — |")
    lines += ["","Chart: `results/map_comparison.png`.","","## 7. Sample image paths","","- Day contact sheet: `results/day_contact_sheet.png` (created only when day examples exist).","- Night contact sheet: `results/night_contact_sheet.png` (created only when night examples exist).","- Simulated-night before/after grid: `results/simulated_night_grid.png` (created only when CCT images exist).","","## 8. Errors, warnings, retries, workarounds, assumptions and deviations","", "- Assumption: run from the project root, with the provided PC config and a venv as requested.","- Only individual CCT images with boxes are selected; annotation JSON is downloaded separately.","- No data, results, or metrics are fabricated. Failed routes and unavailable dependencies are logged in `results/logs/`."]
    lines += ["- Dependency setup: initial venv install attempts encountered Windows file-in-use errors with installer processes; terminated those stuck processes and installed required packages in the venv.","- An initial pipeline attempt had sandbox-blocked HTTPS access; the final run uses the permitted network route if approved. The first attempt produced no data or metrics."]
    lines += [f"- {e}" for e in errors] or ["- No other stage-level exceptions captured."]
    lines += ["- Experiment C is a placeholder; no generator is implemented.","","## 9. Not done / known limitations","","- 5-epoch detector metrics are a pipeline smoke check and are not statistically conclusive.","- Species mode uses category IDs as supplied and does not harmonize taxonomies across datasets.","- Dataset field names and availability may change; HF COCO annotations are parsed from common bbox feature shapes.","- CCT split is grouped by available location/sequence metadata; if absent, fallback is image id.","- DGX config is written but not executed.","","## 10. DGX run instructions","","Use the same venv/dependency setup and run `python src/run_all.py configs/dgx.yaml`. The DGX config changes model to YOLOv8m, image size to 640, epochs to 100, batch to 64 and removes dataset subset limits. Review available GPU memory and dataset access first."]
    return "\n".join(lines)+"\n"

if __name__=="__main__":run()
