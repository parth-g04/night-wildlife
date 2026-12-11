"""Build reviewed and cropped CycleGAN domains from training pools."""
import argparse
from collections import Counter
import shutil

from PIL import Image
import yaml

from gan_geometry import bottom_crop, images_in, read_boxes, write_boxes
from gan_v2_audit import audit
from gan_v2_data import (CLASSES, build_directory, candidate_index, digest, fingerprint, layout_for,
                         layouts, load_v2, log, pool_index, read_json, reusable, reviewed_illumination,
                         write_csv, write_json)

TRAIN_DOMAINS = ("day", "night_ir", "night_color")


def crop_rules(path):
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("layouts"), dict) or not doc["layouts"]:
        raise ValueError(f"Missing approved layouts in {path}")
    rules = {}
    for layout, rule in doc["layouts"].items():
        fraction = float(rule["bottom_fraction"])
        if (not 0 <= fraction < 1 or not str(rule.get("reviewer") or "").strip()
                or not str(rule.get("evidence") or "").strip()):
            raise ValueError(f"Invalid crop decision for {layout} in {path}")
        rules[layout] = fraction
    return rules


def prepare(cfg, style=None):
    paths = cfg["paths"]
    rules_path = paths.get("crop_rules")
    if rules_path is None or not rules_path.is_file():
        if style:
            raise FileNotFoundError(f"Approved camera crop rules required: {rules_path}")
        audit(cfg)
        log("prepare_audit_only", missing_crop_rules=rules_path)
        return
    rules = crop_rules(rules_path)
    pool = pool_index(cfg)
    candidates = candidate_index(cfg, pool)
    review = reviewed_illumination(cfg, pool)
    assigned = layouts(cfg, pool)
    domains = ("day", f"night_{style}") if style else TRAIN_DOMAINS
    selected = sorted((key, domain) for key, domain in review.items()
                      if key[0].startswith("train_") and domain in domains)
    if {domain for _, domain in selected} != set(domains):
        raise ValueError(f"Illumination and annotation review must approve images in {', '.join(domains)}")
    minimum = float(cfg.get("min_retained_box_area", .8))
    if not 0 < minimum <= 1:
        raise ValueError("min_retained_box_area must be in (0, 1]")
    output = paths["dataset"]
    inputs = [paths[k] for k in ("subset", "crop_rules", "illumination_review", "camera_layouts")
              if k in paths and paths[k].is_file()]
    inputs.extend(paths["candidates"].glob("*.csv"))
    inputs.extend(asset for key, _ in selected for asset in (pool[key].image, pool[key].label))
    signature = digest([2, fingerprint(inputs), minimum, CLASSES] + ([domains] if style else []))
    if reusable(output, signature):
        verify_prepared(output, required=domains)
        return
    manifest = []
    rejected = []
    stats = Counter()
    with build_directory(output, signature) as stage:
        for key, domain in selected:
            entry = pool[key]
            source = entry.image
            boxes = read_boxes(entry.label, len(CLASSES))
            with Image.open(source) as image:
                layout = layout_for(entry, image.size, assigned)
                if layout not in rules:
                    raise ValueError(f"No approved crop for layout {layout} ({source})")
                geometry = bottom_crop(image.size, rules[layout])
                transformed = [geometry.box(box) for box in boxes]
                retained = min((ratio for _, ratio in transformed), default=0)
                row = dict(split=entry.pool, filename=source.name, source_image=str(source),
                           source_label=str(entry.label), location=entry.location, layout=layout,
                           domain=domain, heuristic_domain=candidates[key], min_retained=retained)
                if not boxes or any(box is None or ratio + 1e-9 < minimum for box, ratio in transformed):
                    rejected.append({**row, "reason": "empty_label" if not boxes else "box_area_loss"})
                    stats[(domain, "rejected_images", "")] += 1
                    continue
                filename = f"{source.stem}.png"
                target = stage / domain / "images" / filename
                label = stage / domain / "labels" / f"{source.stem}.txt"
                target.parent.mkdir(parents=True, exist_ok=True)
                geometry.apply(image.convert("RGB")).save(target)
                write_boxes(label, [box for box, _ in transformed])
            manifest.append({**row, "image": str(target.relative_to(stage).as_posix()),
                             "label": str(label.relative_to(stage).as_posix()),
                             "geometry": geometry.as_dict(), "class_ids": [box[0] for box in boxes],
                             "retained_by_box": [ratio for _, ratio in transformed]})
            stats[(domain, "images", "")] += 1
            stats[(domain, "locations", entry.location)] += 1
            for cls in {box[0] for box in boxes}:
                stats[(domain, "class_images", CLASSES[cls])] += 1
            for cls, *_ in boxes:
                stats[(domain, "class_boxes", CLASSES[cls])] += 1
        write_json(stage / "manifest.json", manifest)
        approvals = stage / "approvals"
        approvals.mkdir()
        shutil.copyfile(rules_path, approvals / "crop_rules.yaml")
        shutil.copyfile(paths["illumination_review"], approvals / "illumination_review.csv")
        layouts_path = paths.get("camera_layouts")
        if layouts_path and layouts_path.is_file():
            shutil.copyfile(layouts_path, approvals / "camera_layouts.csv")
        columns = ["split", "filename", "source_image", "source_label", "location", "layout",
                   "domain", "heuristic_domain", "min_retained", "reason"]
        write_csv(stage / "rejected.csv", rejected, columns)
        write_csv(stage / "statistics.csv",
                  (dict(domain=d, measure=m, category=c, count=n) for (d, m, c), n in sorted(stats.items())),
                  ["domain", "measure", "category", "count"])
        missing_domains = set(domains) - {row["domain"] for row in manifest}
        if missing_domains:
            report = paths["results"] / "prepare_rejections" / f"{signature[:12]}.csv"
            write_csv(report, rejected, columns)
            raise ValueError(f"All samples rejected in {sorted(missing_domains)}. See {report}")
        verify_prepared(stage, manifest, required=domains)
    log("prepare_complete", output=output, images=len(manifest), rejected=len(rejected))


def verify_prepared(root, manifest=None, required=None):
    if manifest is None:
        manifest = read_json(root / "manifest.json")
    seen = set()
    for domain in TRAIN_DOMAINS:
        directory = root / domain
        if not directory.exists() and domain not in (required or TRAIN_DOMAINS):
            continue
        images = set(images_in(directory / "images"))
        labels = set((directory / "labels").glob("*.txt"))
        if not images:
            raise ValueError(f"No usable approved images in {domain}")
        for row in manifest:
            if row["domain"] != domain:
                continue
            image, label = root / row["image"], root / row["label"]
            expected_pool = "train_day" if domain == "day" else "train_night"
            if (row["split"] != expected_pool or image not in images or label not in labels or
                    image.stem != label.stem or image.stem.casefold() in seen or
                    image.is_symlink() or label.is_symlink() or image.parent != directory / "images" or
                    label.parent != directory / "labels"):
                raise ValueError(f"Invalid prepared image-label pair: {image}, {label}")
            seen.add(image.stem.casefold())
            images.remove(image)
            labels.remove(label)
            with Image.open(image) as decoded:
                if decoded.size != tuple(row["geometry"]["output"]):
                    raise ValueError(f"Unexpected prepared geometry: {image}")
                decoded.verify()
            classes = [box[0] for box in read_boxes(label, len(CLASSES))]
            if not classes or classes != row["class_ids"]:
                raise ValueError(f"Invalid prepared labels: {label}")
        if images or labels:
            raise ValueError(f"Untracked assets in {domain}")
    if len(seen) != len(manifest):
        raise ValueError("Invalid domains in prepared manifest")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    prepare(load_v2(parser.parse_args().config))
