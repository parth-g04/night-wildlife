"""Training and inference adapters for YOLOv8m, RT-DETR-L and Faster R-CNN."""
import csv
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import random
import shutil
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from PIL import Image

from ..common import seed_everything
from ..scene_generation.library import yolo_xyxy
from ..scene_generation.storage import read_json, write_json
from .metrics import ap_summary, detection


def dependencies(family):
    versions = {}
    for package in (("torch", "torchvision") if family == "fasterrcnn" else ("torch", "ultralytics")):
        try:
            versions[package] = version(package)
        except PackageNotFoundError as exc:
            raise RuntimeError(f"Detector requires optional package {package}") from exc
    return versions


def faster_target(row):
    import torch
    return {"boxes": torch.tensor([yolo_xyxy(box, row["size"]) for box in row["boxes"]],
                                  dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor([box[0] + 1 for box in row["boxes"]], dtype=torch.int64)}


def tensor_image(image):
    import torch
    return torch.from_numpy(np.array(image.convert("RGB"), dtype=np.uint8)).permute(2, 0, 1).float().div_(255)


class TrainingImages:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["prepared_image"]) as image:
            return tensor_image(image), faster_target(row)


def collate(batch):
    return tuple(zip(*batch))


def faster_model(settings, num_classes, initial=None):
    import torch
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.ops.misc import FrozenBatchNorm2d

    size = settings["image_size"]
    backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None, trainable_layers=3,
                                  norm_layer=FrozenBatchNorm2d)
    model = FasterRCNN(backbone, num_classes=91, min_size=size, max_size=size * 2,
                       box_detections_per_img=settings["max_detections"],
                       box_score_thresh=settings["score_floor"], box_nms_thresh=settings["nms_iou"])
    for layer in model.modules():
        if isinstance(layer, FrozenBatchNorm2d):
            layer.eps = 0.0
    if initial:
        model.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
    classifier = model.roi_heads.box_predictor.cls_score
    model.roi_heads.box_predictor = FastRCNNPredictor(classifier.in_features, num_classes + 1)
    return model


def ultralytics_model(family, path=None):
    from ultralytics import RTDETR, YOLO
    if family == "rtdetr":
        return RTDETR(str(path or "rtdetr-l.yaml"))
    return YOLO(str(path or "yolov8m.yaml"), task="detect")


def atomic_save(path, value=None, source=None):
    import torch
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as stream:
        temp = Path(stream.name)
    try:
        if source is None:
            torch.save(value, temp)
        else:
            shutil.copyfile(source, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def synchronize(device):
    if str(device).startswith("cuda"):
        import torch
        torch.cuda.synchronize(device)


def native_device(device):
    return device.split(":")[-1] if device.startswith("cuda:") else 0 if device == "cuda" else device


def infer(family, model, rows, settings):
    import torch
    output, timings = {}, {}
    device = settings["device"]
    if family == "fasterrcnn":
        model.eval()
    warm = settings.get("warmup_images", 0)
    for row in [*rows[:warm], *rows]:
        with Image.open(row["prepared_image"]) as img:
            image = img.convert("RGB")
        synchronize(device)
        start = perf_counter()
        with torch.inference_mode():
            if family == "fasterrcnn":
                result = model([tensor_image(image).to(device)])[0]
                boxes = result["boxes"].tolist()
                labels, scores, offset = result["labels"].tolist(), result["scores"].tolist(), 1
            else:
                result = model.predict(image, imgsz=settings["image_size"], verbose=False,
                                       device=native_device(device), conf=settings["score_floor"],
                                       iou=settings["nms_iou"], max_det=settings["max_detections"],
                                       augment=False)[0]
                boxes = result.boxes.xyxy.tolist()
                labels, scores, offset = result.boxes.cls.tolist(), result.boxes.conf.tolist(), 0
        synchronize(device)
        timings[row["id"]] = (perf_counter() - start) * 1000
        detections = [obj for box, cls, score in zip(boxes, labels, scores)
                      if (obj := detection(box, cls, score, row, offset)) is not None
                      and obj["confidence"] >= settings["score_floor"]]
        if any(not 0 <= obj["class_id"] < settings["num_classes"] for obj in detections):
            raise ValueError("Prediction contains a category outside the native class map")
        output[row["id"]] = sorted(detections, key=lambda item: -item["confidence"])[:settings["max_detections"]]
    return output, timings


def load_prediction_model(settings, checkpoint):
    if settings["family"] != "fasterrcnn":
        return ultralytics_model(settings["family"], checkpoint)
    import torch
    model = faster_model(settings, settings["num_classes"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.to(settings["device"]).eval()


def train_ultralytics(settings, data_path, work, initial, resume):
    family = settings["family"]
    if settings["amp"] and settings["device"] != "cpu":
        # Ultralytics' AMP self-check may fetch a separate model. A local AMP probe
        # runs with the configured detector and never fetches auxiliary weights.
        import torch
        from ultralytics.engine import trainer as ul_trainer
        original_amp = ul_trainer.check_amp

        def amp_probe(model):
            previous = model.training
            try:
                model.eval()
                param = next(model.parameters())
                sample = torch.zeros(1, 3, settings["image_size"], settings["image_size"], device=param.device)
                with torch.no_grad(), torch.autocast("cuda"):
                    output = model(sample)
                tensors = [output] if isinstance(output, torch.Tensor) else [x for x in output if isinstance(x, torch.Tensor)]
                return bool(tensors) and all(bool(torch.isfinite(tensor).all()) for tensor in tensors)
            finally:
                model.train(previous)

        ul_trainer.check_amp = amp_probe
    else:
        ul_trainer, original_amp = None, None
    try:
        resume_path = work / "resume.pt"
        directory_log = work / "native_directory.json"
        model = ultralytics_model(family, resume_path if resume and resume_path.is_file() else initial)

        def preserve(trainer):
            if Path(trainer.last).is_file():
                atomic_save(resume_path, source=Path(trainer.last))
            write_json(directory_log, {"directory": str(trainer.save_dir)})

        model.add_callback("on_model_save", preserve)
        if resume and resume_path.is_file():
            model.train(resume=str(resume_path), device=native_device(settings["device"]))
        else:
            existing = sorted(work.glob("native_*"))
            attempt = len([path for path in existing if path.is_dir()]) + 1
            model.train(data=str(data_path), epochs=settings["epochs"], imgsz=settings["image_size"],
                        batch=settings["batch"], lr0=settings["learning_rate"], seed=settings["seed"],
                        device=native_device(settings["device"]), workers=settings["workers"],
                        amp=settings["amp"] and settings["device"] != "cpu", optimizer=settings["optimizer"],
                        project=str(work), name=f"native_{attempt:03d}", exist_ok=False,
                        cache=False, plots=False, pretrained=initial is not None, save=True,
                        deterministic=family != "rtdetr", verbose=False, patience=0, val=True,
                        **settings.get("augmentation", {}))
        native = Path(read_json(directory_log)["directory"])
        best, last = native / "weights" / "best.pt", native / "weights" / "last.pt"
        if not best.is_file() or not last.is_file():
            raise RuntimeError("Ultralytics did not write both best and last weights")
        with (native / "results.csv").open(newline="", encoding="utf-8") as stream:
            history = [{key.strip(): float(value) for key, value in row.items() if value.strip()}
                       for row in csv.DictReader(stream)]
        return best, last, history
    finally:
        if ul_trainer is not None:
            ul_trainer.check_amp = original_amp


def train_faster(settings, dataset, classes, work, initial, resume):
    import torch
    from torch.utils.data import DataLoader

    device = settings["device"]
    model = faster_model(settings, len(classes), initial).to(device)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=settings["learning_rate"], momentum=.9, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])
    amp = settings["amp"] and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    existing = sorted(work.glob("epoch_*.pt"))
    first, best_epoch, best_score, history = 0, None, -1, []
    if existing:
        if not resume:
            raise RuntimeError("Training work exists. Use --resume to continue it.")
        state = torch.load(existing[-1], map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng_cpu"])
        if device.startswith("cuda") and state["rng_cuda"] is not None:
            torch.cuda.set_rng_state(state["rng_cuda"], device)
        first, best_epoch, best_score, history = state["epoch"], state["best_epoch"], state["best_score"], state["history"]
    for epoch in range(first, settings["epochs"]):
        rng = torch.Generator().manual_seed(settings["seed"] + epoch)
        loader = DataLoader(TrainingImages(dataset["train"]), batch_size=settings["batch"], shuffle=True,
                            num_workers=settings["workers"], collate_fn=collate, generator=rng,
                            pin_memory=device.startswith("cuda"))
        model.train()
        total, batches = 0.0, 0
        for images, targets in loader:
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{key: value.to(device, non_blocking=True) for key, value in item.items()} for item in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                loss = sum(model(images, targets).values())
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite Faster R-CNN loss")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
            batches += 1
        predicted, _ = infer("fasterrcnn", model, dataset["val"], settings)
        ap = ap_summary(dataset["val"], predicted, classes, settings["max_detections"], include_curves=False)
        score = ap["mAP50-95"]
        if score is not None and score > best_score:
            best_score, best_epoch = score, epoch + 1
        history.append({"epoch": epoch + 1, "train_loss": total / batches, "val_mAP50": ap["mAP50"],
                        "val_mAP50-95": score, "learning_rate": scheduler.get_last_lr()[0]})
        scheduler.step()
        path = work / f"epoch_{epoch + 1:05d}.pt"
        atomic_save(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                           "epoch": epoch + 1, "best_epoch": best_epoch, "best_score": best_score,
                           "rng_cpu": torch.get_rng_state(),
                           "rng_cuda": torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
                           "history": history})
        # Keep the current validation best and last durable checkpoints.
        keep = {path, work / f"epoch_{best_epoch:05d}.pt"}
        for prior in work.glob("epoch_*.pt"):
            if prior not in keep:
                prior.unlink()
        print(history[-1], flush=True)
    return work / f"epoch_{best_epoch:05d}.pt", work / f"epoch_{settings['epochs']:05d}.pt", history


def train(settings, dataset, classes, work, initial, resume):
    import torch
    seed_everything(settings["seed"])
    torch.set_num_threads(settings["cpu_threads"])
    if settings["family"] == "fasterrcnn":
        return train_faster(settings, dataset, classes, work, initial, resume)
    return train_ultralytics(settings, Path(settings["data_yaml"]), work, initial, resume)
