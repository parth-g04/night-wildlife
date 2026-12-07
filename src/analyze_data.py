"""Dataset summaries, illumination contact sheets and night simulation examples."""
import csv, random
from pathlib import Path
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from common import main_config, get_logger

def contact(rows, tag, path, seed):
    rows=[r for r in rows if r["tag"]==tag]; random.Random(seed).shuffle(rows); rows=rows[:24]
    if not rows: return
    thumbs=[]
    for r in rows:
        try: thumbs.append(Image.open(Path(r["image"])).convert("RGB"))
        except Exception: pass
    if not thumbs:return
    w,h=240,160; sheet=Image.new("RGB",(w*4,h*6),(25,25,25)); d=ImageDraw.Draw(sheet)
    for i,im in enumerate(thumbs):
        im.thumbnail((w-8,h-25)); x=(i%4)*w; y=(i//4)*h
        sheet.paste(im,(x+(w-im.width)//2,y)); d.text((x+4,y+h-20),Path(rows[i]["image"]).name[:30],fill="white")
    sheet.save(path)

def main():
    cfg=main_config(); log=get_logger("analyze",cfg); result=cfg["_paths"]["results"]; result.mkdir(exist_ok=True)
    summary={}
    for ds in ("cct","ena24"):
        f=cfg["_paths"]["processed"]/ds/"meta.csv"
        rows=list(csv.DictReader(f.open(encoding="utf-8"))) if f.exists() else []
        for r in rows: r["image"]=str(cfg["_root"]/r["image"])
        summary[ds]={"images":len(rows),"day":sum(r["tag"]=="day" for r in rows),"night":sum(r["tag"]=="night" for r in rows),"boxes":sum(int(r["boxes"]) for r in rows)}
        if ds=="cct":
            contact(rows,"day",result/"day_contact_sheet.png",cfg["seed"])
            contact(rows,"night",result/"night_contact_sheet.png",cfg["seed"]+1)
    # Before/after grid from any CCT processed images.
    cct=cfg["_paths"]["processed"]/"cct"/"all"/"images"
    files=list(cct.glob("*.jpg")) if cct.exists() else []
    if files:
        import sys; sys.path.insert(0,str(Path(__file__).parent))
        from augment_night import simulate_night
        random.Random(cfg["seed"]).shuffle(files); files=files[:12]
        sheet=Image.new("RGB",(4*300,6*190),(20,20,20)); draw=ImageDraw.Draw(sheet)
        for i,f in enumerate(files):
            orig=Image.open(f).convert("RGB"); night=simulate_night(orig,cfg["seed"]+i)
            x=(i%4)*300; y=(i//4)*190
            for j,im in enumerate((orig,night)):
                im.thumbnail((145,160)); sheet.paste(im,(x+j*150,y)); draw.text((x+j*150,y+162),"day" if j==0 else "simulated night",fill="white")
        sheet.save(result/"simulated_night_grid.png")
    (result/"data_summary.json").write_text(__import__("json").dumps(summary,indent=2),encoding="utf-8")
    log.info("Dataset summary: %s",summary)
if __name__=="__main__": main()
