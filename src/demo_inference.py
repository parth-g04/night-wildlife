"""Image handling and CPU-only adapters for the Streamlit demo."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from .demo_artifacts import read_gan_v2_release, stamp
from .detector_experiments.adapters import infer, load_prediction_model
from .gan_inference import NightTranslator
from .scene_generation.composition import Rejected, coco_rle, yolo_row
from .scene_generation.library import load_mask
from .scene_generation.storage import assert_file, read_json, stage_input
from .scene_generation.v2 import load_generator
from .scene_generation.v2.quality import compatibility, screen
from .scene_generation.v2.render import source_keys

MAX_BYTES = 15 * 1024**2
MAX_PIXELS = 12_000_000


def decode_upload(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Upload a JPEG or PNG up to 15 MB.")
    try:
        with Image.open(BytesIO(data)) as photo:
            if photo.format not in {"JPEG", "PNG"} or getattr(photo, "n_frames", 1) != 1:
                raise ValueError("Upload a single JPEG or PNG image.")
            if photo.width * photo.height > MAX_PIXELS:
                raise ValueError("Choose an image of at most 12 megapixels.")
            return ImageOps.exif_transpose(photo).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError):
        raise ValueError("The image could not be decoded. Choose a valid JPEG or PNG.") from None


def png(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def aspect_restored(data, size):
    """Undo square presentation scaling without changing the native model output."""
    with Image.open(BytesIO(data)) as image:
        return png(image.convert("RGB").resize(size, Image.Resampling.BICUBIC))


def detection_document(run, size, confidence, labels):
    return json.dumps({"checkpoint_sha256": run.checkpoint_hash, "experiment": run.experiment,
                       "detector": run.detector, "size": list(size), "minimum_confidence": confidence,
                       "coordinates": "source-pixel XYXY", "detections": labels}, indent=2)


def input_id(data):
    return sha256(data).hexdigest()


def cpu_threads():
    import torch

    return min(torch.get_num_threads(), 4)


def translator(paths, release=None):
    import torch

    torch.set_num_threads(cpu_threads())
    if release is not None:
        record = read_gan_v2_release(release)
        commit = subprocess.run(["git", "-C", str(paths.cyclegan), "rev-parse", "HEAD"], check=True,
                                capture_output=True, text=True).stdout.strip()
        if commit != record["commit"]:
            raise ValueError("Pinned CycleGAN checkout differs from the V2 training receipt")
        assert_file(record["checkpoint"], record["sha256"])
        model = NightTranslator(checkpoint=record["checkpoint"], upstream=paths.cyclegan, device="cpu",
                                version="v2", size=record["size"])
        if model.metadata["sha256"] != record["sha256"]:
            raise ValueError("V2 checkpoint changed while loading")
        model.metadata.update(style=record["style"], publication=str(release))
        return model
    if paths.gan_checkpoint.name != "40_net_G_A.pth":
        raise ValueError("The demo requires the epoch-40 A-to-B generator")
    return NightTranslator(checkpoint=paths.gan_checkpoint, upstream=paths.cyclegan, device="cpu")


def translated(model, image):
    start = perf_counter()
    output, metadata = model.translate(image)
    elapsed_ms = round((perf_counter()-start)*1000, 1)
    return png(output), {
        **{key: metadata[key] for key in ("model", "version", "epoch", "device", "sha256", "size")},
        "checkpoint": Path(metadata["checkpoint"]).name,
        "inference_ms": elapsed_ms,
        **{key: metadata[key] for key in ("style", "publication") if key in metadata},
    }


def detector_settings(run):
    settings = run.settings
    size, limit = int(settings["image_size"]), int(settings["max_detections"])
    nms = float(settings["nms_iou"])
    if not 32 <= size <= 1600 or not 1 <= limit <= 300 or not 0 < nms <= 1:
        raise ValueError("Invalid detector inference settings")
    return {"family": settings["family"], "image_size": size, "num_classes": len(run.classes),
            "max_detections": limit, "score_floor": .01, "nms_iou": nms, "device": "cpu",
            "warmup_images": 0}


def load_detector(run, file_stamp):
    import torch

    if run.checkpoint is None or stamp(run.checkpoint) != file_stamp:
        raise ValueError("Detector checkpoint changed. Refresh the artifact list.")
    assert_file(run.checkpoint, run.checkpoint_hash)
    torch.set_num_threads(cpu_threads())
    settings = detector_settings(run)
    model = load_prediction_model(settings, run.checkpoint)
    if settings["family"] != "fasterrcnn":
        names = model.names
        detected = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
        if detected != run.classes:
            raise ValueError("Checkpoint classes do not match its wildlife training dataset")
    return model, settings, Lock()


def detect(resource, run, photo, confidence):
    model, settings, lock = resource
    with TemporaryDirectory(prefix="wildlife-demo-") as temp:
        path = Path(temp) / "input.png"
        photo.save(path)
        row = dict(id="demo", prepared_image=str(path), split="demo", size=list(photo.size))
        with lock:
            results, timings = infer(settings["family"], model, [row], {**settings, "score_floor": confidence})
    preview = photo.copy()
    draw = ImageDraw.Draw(preview)
    labels = []
    for item in results["demo"]:
        name = run.classes[item["class_id"]]
        box, score = item["bbox_xyxy"], item["confidence"]
        x, y = box[:2]
        color = "#ffc068"
        draw.rectangle(box, outline=color, width=max(2, photo.width // 350))
        label = f"{name}  {score:.0%}"
        y = max(0, y-15)
        draw.rectangle(draw.textbbox((x+3, y+1), label), fill="#1c251f")
        draw.text((x+3, y+1), label, fill=color)
        labels.append(dict(Species=name, Confidence=round(score, 4), Bounds=[round(v, 1) for v in box]))
    return png(preview), labels, timings["demo"]


def load_scene(paths):
    generator = load_generator(paths.scene_config, profile=paths.scene_profile, output=paths.scene_run)
    audit = generator.cfg["source_run"] / "inspect-datasets"
    stage_input(audit)
    rows = read_json(audit / "items.json")
    return generator, [row for row in rows if row["split"] in {"val", "test"}], compatibility(generator)[0]


def assignment(assets, categories, count, seed=42):
    """Find distinct approved source images for a class prefix and remaining slots."""
    if len(categories) > count:
        return None
    ordered = sorted(assets, key=lambda asset: asset["id"])
    random.Random(seed).shuffle(ordered)
    slots = [*categories, *([None] * (count-len(categories)))]

    def pick(i, used):
        if i == count:
            return []
        for asset in ordered:
            if slots[i] is not None and asset["class"] != slots[i]:
                continue
            keys = source_keys(asset)
            if keys & used:
                continue
            rest = pick(i+1, used | keys)
            if rest is not None:
                return [asset["id"], *rest]
        return None

    return pick(0, set())


def category_options(assets, prefix, count):
    return [category for category in sorted({row["class"] for row in assets})
            if assignment(assets, [*prefix, category], count) is not None]


def scene_annotations(scene, classes, directory):
    w, h = scene["size"]
    yolo = []
    coco = {"images": [{"id": 1, "file_name": "scene.png", "width": w, "height": h}],
            "categories": [{"id": i+1, "name": name} for i, name in sorted(classes.items())],
            "annotations": []}
    for i, obj in enumerate(scene["instances"], 1):
        cls, *coords = yolo_row(obj["category_id"], obj["bbox"], scene["size"])
        yolo.append(f"{cls} " + " ".join(f"{coord:.8f}" for coord in coords) + "\n")
        visible = load_mask(directory / obj["mask"], scene["size"])
        coco["annotations"].append(dict(id=i, image_id=1, category_id=cls+1, bbox=obj["bbox"],
                                        area=int(visible.sum()), segmentation=coco_rle(visible), iscrowd=0))
    return "".join(yolo), json.dumps(coco, indent=2)


def generate_scene(resource, background, categories, seed, placement):
    gen, held, pairs = resource
    asset_ids = assignment(pairs[background][0], categories, len(categories), seed)
    if asset_ids is None:
        raise Rejected("There are too few distinct approved sources for this combination")
    request = gen.layout(categories=categories, background_id=background, seed=seed,
                         placements=placement, asset_ids=asset_ids)
    start = perf_counter()
    with TemporaryDirectory(prefix="wildlife-scene-") as tmp:
        root = Path(tmp)
        saved = root / request["id"]
        saved.mkdir()
        gen.save(request, saved)
        record = read_json(saved / "scene.json")
        selected, rows = screen(gen, [record], root, held, 1)
        if not selected:
            why = " · ".join(rows[0]["exclusion_reasons"]) or "No scene passed screening"
            raise Rejected(why)
        classes = gen.cfg["datasets"][gen.cfg["animal_dataset"]]["classes"]
        yolo, coco = scene_annotations(record, classes, saved)
        return dict(image=(saved / record["image"]).read_bytes(), annotated=(saved / record["overlay"]).read_bytes(),
                    yolo=yolo, coco=coco, counts=dict(Counter(obj["class"] for obj in record["instances"])),
                    metadata=dict(seed=seed, background=background, illumination=record["illumination"],
                                  screening=rows[0]["status"], flags=rows[0]["flags"],
                                  overlap=record["pair_overlap"], elapsed_ms=round((perf_counter()-start)*1000, 1)))
