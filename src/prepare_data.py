"""Convert COCO style data to YOLO labels, tag illumination, split and validate."""
from __future__ import annotations
import csv, json, random, shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageStat
from common import main_config, get_logger, seed_everything

def illumination(path, brightness, saturation, captured=None):
    im=Image.open(path).convert("RGB"); stat=ImageStat.Stat(im)
    mean=sum(stat.mean)/3
    hsv=im.convert("HSV"); sat=ImageStat.Stat(hsv).mean[1]
    if captured:
        try:
            hour=datetime.fromisoformat(str(captured).replace("Z","+00:00")).hour
            return ("day" if 6 <= hour < 18 else "night"), mean, sat, "timestamp_hour_06_18"
        except (ValueError, TypeError): pass
    return ("night" if mean < brightness or sat < saturation else "day"), mean, sat, "brightness_or_saturation"

def write_yolo(record, outroot, mode):
    src=Path(record["image"]); im=Image.open(src); w,h=im.size
    stem=src.stem
    image_out=outroot/"images"/f"{stem}.jpg"; label_out=outroot/"labels"/f"{stem}.txt"
    image_out.parent.mkdir(parents=True,exist_ok=True); label_out.parent.mkdir(parents=True,exist_ok=True)
    if src.resolve()!=image_out.resolve():
        # Preserve JPEG bytes rather than recompressing full-resolution source images.
        if src.suffix.lower() in (".jpg", ".jpeg"):
            shutil.copy2(src,image_out)
        else:
            im.convert("RGB").save(image_out,quality=95)
    lines=[]; removed=0
    for ann in record.get("annotations",[]):
        box=ann.get("bbox",[])
        if len(box)<4: removed+=1; continue
        x,y,bw,bh=map(float,box)
        x1=max(0,x); y1=max(0,y); x2=min(w,x+bw); y2=min(h,y+bh)
        if x2<=x1 or y2<=y1: removed+=1; continue
        cid=0
        if mode=="species": cid=max(0,int(ann.get("category_id",0))-1)
        xc=((x1+x2)/2)/w; yc=((y1+y2)/2)/h; nw=(x2-x1)/w; nh=(y2-y1)/h
        if not all(0<=v<=1 for v in (xc,yc,nw,nh)): removed+=1; continue
        lines.append(f"{cid} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
    label_out.write_text("\n".join(lines),encoding="utf-8")
    return image_out,label_out,len(lines),removed

def cct_records(cfg):
    f=cfg["_paths"]["raw"]/"cct"/"records.json"
    return json.loads(f.read_text()) if f.exists() else []

def ena_records(cfg):
    f=cfg["_paths"]["raw"]/"ena24"/"records.json"
    if not f.exists(): return []
    records=[]
    for rec in json.loads(f.read_text()):
        row=rec.get("row",{}); annotations=[]
        # Hugging Face conversion varies; support COCO boxes and common object-detection fields.
        for key in ("annotations","objects","objects_detection","detections"):
            val=row.get(key)
            if isinstance(val,dict):
                boxes=val.get("bbox",val.get("boxes",[])); cats=val.get("category",val.get("category_id",val.get("classes",[])))
                for i,b in enumerate(boxes):
                    if len(b)==4:
                        # Common datasets features use COCO x,y,w,h; xyxy is recognized by explicit format.
                        if val.get("bbox_format")=="xyxy": b=[b[0],b[1],b[2]-b[0],b[3]-b[1]]
                        annotations.append({"bbox":b,"category_id":cats[i] if i<len(cats) else 0})
            elif isinstance(val,list): annotations.extend(val)
        records.append({"image":rec["image"],"annotations":annotations})
    return records

def process(cfg, log):
    seed_everything(cfg["seed"]); root=cfg["_paths"]["processed"]; mode=cfg.get("class_mode","animal")
    if mode not in ("animal","species"): raise ValueError("class_mode must be animal or species")
    b=cfg["day_night"]["brightness_threshold"]; s=cfg["day_night"]["saturation_threshold"]
    stats={"removed":0,"boxes":0,"invalid":0}
    allrows=[]
    cct=[]
    for r in cct_records(cfg):
        try:
            image,label,n,removed=write_yolo(r,root/"cct"/"all",mode)
            stats["removed"]+=removed; stats["boxes"]+=n
            inf=r.get("info",{}); tag,mean,sat,tag_method=illumination(image,b,s,inf.get("date_captured"))
            group=str(inf.get("location", inf.get("seq_id", inf.get("sequence_id",image.stem))))
            allrows.append({"dataset":"cct","image":str(image.relative_to(cfg["_root"])),"label":str(label.relative_to(cfg["_root"])),"tag":tag,"tag_method":tag_method,"mean_brightness":mean,"mean_saturation":sat,"group":group,"boxes":n})
        except Exception as e: log.warning("CCT record skipped %s",e)
    groups=defaultdict(list)
    for row in allrows: groups[row["group"]].append(row)
    keys=list(groups); random.Random(cfg["seed"]).shuffle(keys); nval=max(1,round(len(keys)*cfg["data"]["val_fraction"])) if len(keys)>1 else 0
    valgroups=set(keys[:nval])
    for row in allrows:
        split=("val_" if row["group"] in valgroups else "train_")+row["tag"]
        row["split"]=split; place_row(row,root/"cct",split,cfg)
    enarows=[]
    for r in ena_records(cfg):
        if not r["annotations"]: continue
        try:
            image,label,n,removed=write_yolo(r,root/"ena24"/"test",mode)
            stats["removed"]+=removed; stats["boxes"]+=n
            tag,mean,sat,tag_method=illumination(image,b,s)
            row={"dataset":"ena24","image":str(image.relative_to(cfg["_root"])),"label":str(label.relative_to(cfg["_root"])),"tag":tag,"tag_method":tag_method,"mean_brightness":mean,"mean_saturation":sat,"group":"test","boxes":n,"split":"test"}
            enarows.append(row)
            sim= root/"ena24"/"test_sim_night"; sim_img=sim/"images"/image.name; sim_lbl=sim/"labels"/label.name
            sim_img.parent.mkdir(parents=True,exist_ok=True); sim_lbl.parent.mkdir(parents=True,exist_ok=True)
            from augment_night import simulate_night
            sim_source=Image.open(image).convert("RGB")
            # The detector evaluates at 320px; cap simulation copies at 640px to keep the
            # full-resolution sensor-noise pass small while normalized boxes stay valid.
            sim_source.thumbnail((640,640))
            simulate_night(sim_source,cfg["seed"]+len(enarows)).save(sim_img)
            shutil.copy2(label,sim_lbl)
        except Exception as e: log.warning("ENA record skipped %s",e)
    write_meta(root/"cct"/"meta.csv",allrows); write_meta(root/"ena24"/"meta.csv",enarows)
    log.info("Labels: boxes=%d removed=%d invalid=%d",stats["boxes"],stats["removed"],stats["invalid"])
    return {"cct":allrows,"ena24":enarows,"stats":stats}

def place_row(row, root, split, cfg):
    src=cfg["_root"]/row["image"]; lab=cfg["_root"]/row["label"]
    dest=root/split
    for folder,source in (("images",src),("labels",lab)):
        p=dest/folder/source.name; p.parent.mkdir(parents=True,exist_ok=True)
        if source.resolve()!=p.resolve(): shutil.copy2(source,p)
    row["image"]=str((dest/"images"/src.name).relative_to(cfg["_root"])); row["label"]=str((dest/"labels"/lab.name).relative_to(cfg["_root"]))

def write_meta(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=["dataset","image","label","tag","tag_method","mean_brightness","mean_saturation","group","boxes","split"]
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    cfg=main_config(); process(cfg,get_logger("prepare",cfg))
if __name__=="__main__": main()
