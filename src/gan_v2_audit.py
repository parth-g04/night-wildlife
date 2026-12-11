"""Camera-layout sampling, visual inspection, and quantitative crop impact."""
from collections import defaultdict
from hashlib import sha256
from itertools import islice

from PIL import Image, ImageDraw

from gan_geometry import bottom_crop, read_boxes
from gan_v2_data import (CLASSES, build_directory, candidate_index, digest, fingerprint, layout_for,
                         layouts, log, pool_index, reusable, reviewed_illumination, write_csv)

CROP_FRACTIONS = (.03, .05, .07, .10)
CROP_COLORS = ("#ffe04c", "#ff8c1a", "#ff4672", "#a868ff")


def sheet(path, rows, columns, tile=(340, 235), *, page_size=5):
    """Write labeled montages. Image files used as inputs are read-only."""
    width, height = tile
    path.parent.mkdir(parents=True, exist_ok=True)
    pages = iter(rows)
    for page in range(1, 1000000):
        batch = list(islice(pages, page_size))
        if not batch:
            break
        canvas = Image.new("RGB", (columns*width, len(batch)*height), "#181818")
        draw = ImageDraw.Draw(canvas)
        for row, cells in enumerate(batch):
            for col, (title, image) in enumerate(cells):
                thumb = image.copy()
                thumb.thumbnail((width-12, height-28), Image.Resampling.LANCZOS)
                x, y = col*width, row*height
                draw.text((x+6, y+4), title, fill="white")
                canvas.paste(thumb, (x+(width-thumb.width)//2, y+23))
        canvas.save(path.with_name(f"{path.stem}_{page:03d}.png"))


def annotate(image, boxes, boundaries=False):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for cls, x, y, bw, bh in boxes:
        xy = ((x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h)
        draw.rectangle(xy, outline="#00ff9a", width=2)
        draw.text((max(0, xy[0]), max(0, xy[1]-12)), CLASSES[cls], fill="#00ff9a")
    if boundaries:
        for fraction, color in zip(CROP_FRACTIONS, CROP_COLORS):
            bottom = bottom_crop(image.size, fraction).crop[-1]
            draw.line((0, bottom, w, bottom), fill=color, width=2)
            draw.text((3, max(0, bottom-13)), f"{fraction:.0%}", fill=color)
    return image


def audit(cfg, *, camera=True, impact=True):
    pool = pool_index(cfg)
    candidates = candidate_index(cfg, pool)
    assigned = layouts(cfg, pool)
    review_path = cfg["paths"].get("illumination_review")
    review = reviewed_illumination(cfg, pool) if review_path and review_path.is_file() else {}
    paths = cfg["paths"]
    entries = [entry for key, entry in sorted(pool.items())
               if key in candidates or key[0] in {"val_day", "val_night"}]
    inputs = [paths[k] for k in ("subset", "camera_layouts", "illumination_review")
              if k in paths and paths[k].is_file()]
    inputs.extend(paths["candidates"].glob("*.csv"))
    inputs.extend(asset for entry in entries for asset in (entry.image, entry.label))
    signature = digest([2, cfg["seed"], cfg.get("audit_samples_per_group", 4), camera, impact,
                        fingerprint(inputs)])
    name = "combined" if camera and impact else ("camera" if camera else "crop")
    output = paths["results"] / "audit" / f"{name}-{signature[:12]}"
    if not reusable(output, signature):
        with build_directory(output, signature) as stage:
            groups, samples = audit_outputs(cfg, entries, candidates, assigned, review, stage, camera, impact)
        log("audit_complete", output=output, groups=groups, samples=samples)
    return output


def audit_outputs(cfg, entries, candidates, assigned, review, output, camera, impact):
    groups = defaultdict(list)
    summary = defaultdict(lambda: defaultdict(float))
    image_rows = []
    for entry in entries:
        key = entry.key
        with Image.open(entry.image) as image:
            dimensions = image.size
        boxes = read_boxes(entry.label, len(CLASSES))
        domain = review.get(key, candidates.get(key, key[0]))
        layout = layout_for(entry, dimensions, assigned)
        groups[(layout, domain)].append((entry, boxes))
        image_rows.append(dict(split=key[0], filename=key[1], location=entry.location,
                               layout=layout, domain=domain, width=dimensions[0], height=dimensions[1],
                               label_status="labeled" if boxes else "empty",
                               domain_status="reviewed" if key in review else "heuristic_or_pool"))
        if not impact:
            continue
        classes = {"all": boxes}
        for cls in {box[0] for box in boxes}:
            classes[CLASSES[cls]] = [box for box in boxes if box[0] == cls]
        for fraction in CROP_FRACTIONS:
            geometry = bottom_crop(dimensions, fraction)
            for name, class_boxes in classes.items():
                ratios = [geometry.box(box)[1] for box in class_boxes]
                stat = summary[(layout, domain, fraction, name)]
                stat["images"] += 1
                stat["boxes"] += len(ratios)
                stat["affected_images"] += any(r < 1-1e-9 for r in ratios)
                stat["affected_boxes"] += sum(r < 1-1e-9 for r in ratios)
                stat["fully_removed_boxes"] += ratios.count(0.0)
                for (_, x, y, w, h), ratio in zip(class_boxes, ratios):
                    image_w, image_h = dimensions
                    width = min(1, x+w/2) - max(0, x-w/2)
                    height = min(1, y+h/2) - max(0, y-h/2)
                    area = width*height*image_w*image_h
                    stat["original_area_px"] += area
                    stat["retained_area_px"] += area*ratio
    if camera:
        write_csv(output / "camera_inventory.csv", image_rows,
                  ["split", "filename", "location", "layout", "domain", "width", "height",
                   "label_status", "domain_status"])
        write_csv(output / "illumination_review_template.csv",
                  ({"split": row["split"], "filename": row["filename"], "domain": "", "reviewer": "",
                    "annotations_complete": ""}
                   for row in image_rows if row["split"] != "val_day"),
                  ["split", "filename", "domain", "reviewer", "annotations_complete"])
    if impact:
        fields = ["layout", "domain", "crop_fraction", "class_name", "images", "boxes",
                  "affected_images", "affected_boxes", "fully_removed_boxes",
                  "retained_area_px", "original_area_px", "retained_area_fraction"]
        rows = []
        for (layout, domain, fraction, name), counts in sorted(summary.items()):
            rows.append(dict(layout=layout, domain=domain, crop_fraction=fraction, class_name=name,
                             **counts, retained_area_fraction=(counts["retained_area_px"] /
                                counts["original_area_px"] if counts["original_area_px"] else None)))
        write_csv(output / "crop_impact.csv", rows, fields)

    limit = int(cfg.get("audit_samples_per_group", 4))
    if limit < 1:
        raise ValueError("audit_samples_per_group must be positive")
    sample_index = []
    for number, ((layout, domain), entries) in enumerate(sorted(groups.items()), 1):
        selected = sorted(entries, key=lambda item: sha256(
            f"{cfg['seed']}:{item[0].key}".encode()).digest())[:limit]
        name = f"group_{number:04d}"
        rows = []
        crop_rows = []
        for entry, boxes in selected:
            sample_index.append(dict(group=name, layout=layout, domain=domain,
                                     split=entry.pool, filename=entry.image.name, source=str(entry.image)))
            with Image.open(entry.image) as source:
                original = source.convert("RGB")
            w, h = original.size
            if camera:
                rows.append([(entry.image.name, annotate(original, boxes, True)),
                             ("Bottom 15% at source resolution", original.crop((0, int(h*.85), w, h)))])
            if impact:
                cells = [(entry.image.name, annotate(original, boxes, True))]
                for fraction in CROP_FRACTIONS:
                    geo = bottom_crop(original.size, fraction)
                    clipped = [transformed for box in boxes if (transformed := geo.box(box)[0]) is not None]
                    cells.append((f"Crop {fraction:.0%}", annotate(geo.apply(original), clipped)))
                crop_rows.append(cells)
        if camera:
            sheet(output / "overlays" / f"{name}.png", rows, 2)
        if impact:
            sheet(output / "crops" / f"{name}.png", crop_rows, 5)
    write_csv(output / "sample_index.csv", sample_index,
              ["group", "layout", "domain", "split", "filename", "source"])
    return len(groups), len(sample_index)
