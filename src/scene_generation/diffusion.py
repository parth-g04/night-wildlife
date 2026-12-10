"""Optional, local-model diffusion refinement restricted to exterior seams."""
import importlib.metadata
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .library import load_mask, save_mask
from .review import bundle
from .storage import assert_file, checksum, write_json


def backend():
    try:
        import torch
        from diffusers import StableDiffusionInpaintPipeline
    except ImportError as exc:
        raise RuntimeError("Optional diffusion dependencies are missing. See docs/SCENE_GENERATION.md.") from exc
    return torch, StableDiffusionInpaintPipeline


def refine(cfg, exported, scene_root, output, limit):
    torch, pipeline_type = backend()
    settings = cfg["diffusion"]
    device = torch.device(settings["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Configured diffusion CUDA device is unavailable")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipeline = pipeline_type.from_pretrained(settings["model"], revision=settings.get("revision"),
                                             variant=settings.get("variant"),
                                             use_safetensors=settings.get("use_safetensors", True),
                                             local_files_only=True, torch_dtype=dtype).to(device)
    cards, results = [], []
    candidates = [item for item in exported if item["scene"]["instances"]][:limit]
    for item in candidates:
        scene = item["scene"]
        source = scene_root / scene["id"]
        original_path = source / scene["image"]
        assert_file(original_path, item["image_sha256"])
        with Image.open(original_path) as image:
            image = image.convert("RGB")
        occupied = np.zeros((image.height, image.width), dtype=bool)
        for instance in scene["instances"]:
            occupied |= load_mask(source / instance["full_mask"], image.size)
        silhouette = Image.fromarray(occupied.astype(np.uint8) * 255)
        expanded = np.asarray(silhouette.filter(ImageFilter.MaxFilter(2 * settings["band_pixels"] + 1))) > 0
        editable = expanded & ~occupied
        mask = Image.fromarray(editable.astype(np.uint8) * 255)
        pad = (0, 0, -image.width % 8, -image.height % 8)
        seed = scene["seed"]
        generator = torch.Generator(device=device).manual_seed(seed)
        with torch.inference_mode():
            response = pipeline(prompt=settings["prompt"], negative_prompt=settings["negative_prompt"],
                                image=ImageOps.expand(image, pad), mask_image=ImageOps.expand(mask, pad),
                                width=image.width + pad[2], height=image.height + pad[3],
                                strength=settings["strength"], guidance_scale=settings["guidance_scale"],
                                num_inference_steps=settings["steps"], generator=generator)
        if response.nsfw_content_detected and response.nsfw_content_detected[0]:
            results.append({"id": scene["id"], "status": "rejected", "reason": "model_safety_flag"})
            continue
        candidate = response.images[0].convert("RGB").crop((0, 0, image.width, image.height))
        refined = Image.composite(candidate, image, mask)
        if not np.array_equal(np.asarray(refined)[~editable], np.asarray(image)[~editable]):
            raise ValueError("Protected scene geometry changed")
        output_path = output / f"{scene['id']}.png"
        refined.save(output_path)
        mask_path = output / f"{scene['id']}_edit.png"
        save_mask(mask_path, editable)
        record = {"id": scene["id"], "status": "pending", "source_sha256": item["image_sha256"],
                  "output_sha256": checksum(output_path), "seed": seed, "settings": settings,
                  "diffusers": importlib.metadata.version("diffusers"), "torch": torch.__version__,
                  "pipeline": "StableDiffusionInpaintPipeline", "condition": "outside_full_instance_masks",
                  "layout": str(source / scene["layout"]), "training_export": False}
        results.append(record)
        cards.append({"id": scene["id"], "files": [original_path, output_path, mask_path], "record": record,
                      "description": f"{scene['illumination']} exterior-seam refinement"})
    review_dir = output / "review"
    review_dir.mkdir()
    bundle("diffusion", cards, review_dir, cfg["review"])
    write_json(output / "items.json", results)
