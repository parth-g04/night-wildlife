"""Fetch bounded image subsets; metadata download is small and images are individual objects."""
from __future__ import annotations
import json, random
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice
from pathlib import Path
from urllib.parse import quote
import requests
from common import main_config, get_logger, seed_everything

CCT_BBOX = "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_bboxes_20200316.json"
CCT_BASES = (
    "https://us-west-2.opendata.source.coop/agentmorris/lila-wildlife/caltech-unzipped/cct_images/",
    "https://lilawildlife.blob.core.windows.net/lila-wildlife/caltech-unzipped/cct_images/",
)
HF_DATASET = "davanstrien/ena24-detection"

def download_cct(cfg, log):
    raw = cfg["_paths"]["raw"] / "cct"; raw.mkdir(parents=True, exist_ok=True)
    annpath = raw / "bbox_annotations.json"
    try:
        if not annpath.exists():
            r = requests.get(CCT_BBOX, timeout=60); r.raise_for_status(); annpath.write_bytes(r.content)
        coco = json.loads(annpath.read_text(encoding="utf-8"))
        images = {i["id"]: i for i in coco.get("images", [])}
        anns = {}
        for a in coco.get("annotations", []):
            if a.get("bbox") and a.get("image_id") in images: anns.setdefault(a["image_id"], []).append(a)
        chosen = list(anns)
        random.Random(cfg["seed"]).shuffle(chosen)
        limit = cfg["data"].get("cct_limit") or len(chosen); chosen = chosen[:limit]
        def fetch(iid):
            im = images[iid]; name = im.get("file_name", "")
            target = raw / "images" / Path(name).name; target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                rel = quote(name.replace("\\", "/").removeprefix("cct_images/"), safe="/._- ")
                failures=[]
                for base in CCT_BASES:
                    try:
                        response = requests.get(base + rel, timeout=30); response.raise_for_status(); target.write_bytes(response.content); break
                    except Exception as e: failures.append(f"{base}: {e}")
                else:
                    return None, (name, " | ".join(failures))
            return {"image": str(target.relative_to(cfg["_root"])), "info": im, "annotations": anns[iid]}, None
        out=[]; failed=[]
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures=[pool.submit(fetch,iid) for iid in chosen]
            for future in as_completed(futures):
                rec, failure=future.result()
                if rec: out.append(rec)
                elif failure: failed.append(failure)
        # Keep a deterministic input order despite concurrent completion.
        by_name={Path(rec["image"]).name:rec for rec in out}
        out=[by_name.get(Path(images[i]["file_name"]).name) for i in chosen]
        out=[rec for rec in out if rec]
        for name, reason in failed[:10]: log.warning("CCT image failed both configured routes %s: %s",name,reason)
        if len(failed)>10: log.warning("CCT: %d additional image download failures",len(failed)-10)
        (raw / "records.json").write_text(json.dumps(out), encoding="utf-8")
        log.info("CCT: downloaded/available %d images from %d selected bbox records", len(out), len(chosen))
        return len(out)
    except Exception as e:
        log.exception("CCT metadata/download failed: %s", e); return 0

def download_ena(cfg, log):
    raw = cfg["_paths"]["raw"] / "ena24"; raw.mkdir(parents=True, exist_ok=True)
    record_path = raw / "records.json"
    if record_path.exists():
        cached = json.loads(record_path.read_text(encoding="utf-8"))
        if cached and all((cfg["_root"] / row["image"]).exists() for row in cached):
            log.info("ENA24: reusing %d complete raw images", len(cached)); return len(cached)
    try:
        from datasets import load_dataset
        ds = load_dataset(HF_DATASET, split="train", streaming=True)
        limit = cfg["data"].get("ena_limit") or 10**12
        records=[]
        for idx, row in enumerate(islice(ds,limit)):
            image = row.get("image")
            if image is None: continue
            target=raw / "images" / f"{idx:06d}.jpg"; target.parent.mkdir(parents=True, exist_ok=True)
            image.convert("RGB").save(target, quality=95)
            records.append({"image": str(target.relative_to(cfg["_root"])), "row": {k:v for k,v in row.items() if k != "image"}})
        record_path.write_text(json.dumps(records, default=str), encoding="utf-8")
        log.info("ENA24: downloaded/available %d images",len(records)); return len(records)
    except Exception as e:
        log.exception("ENA24 datasets-library route failed: %s",e)
        return 0

def main():
    cfg=main_config(); seed_everything(cfg["seed"]); log=get_logger("download",cfg)
    download_cct(cfg,log); download_ena(cfg,log)
if __name__ == "__main__": main()
