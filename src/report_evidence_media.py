"""Copy a bounded selection of saved report images using publication receipts."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

from PIL import Image

from .demo_artifacts import ARTIFACT_ERRORS, safe_file
from .scene_generation.storage import checksum, digest, safe_id


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def take(evidence, stage, name, kind, run, scope, label, *, proof=None, marker_hash=None, signature_only=False):
    try:
        marker = safe_file(stage, "_complete.json")
        if marker_hash is not None and checksum(marker) != marker_hash:
            raise ValueError(f"Publication marker differs from its work receipt: {marker}")
        path = safe_file(stage, name)
        payload = evidence.published_bytes(stage, name, signature_only=signature_only)
        if marker_hash is not None and evidence.sources[str(marker)]["sha256"] != marker_hash:
            raise ValueError(f"Publication marker changed during collection: {marker}")
        with Image.open(BytesIO(payload)) as image:
            width, height = image.size
            image.verify()
        slug = re.sub(r"[^a-zA-Z0-9_-]", "_", path.stem)[:45]
        output = f"images/{kind}/{slug}_{digest([str(path), str(run), scope])[:12]}{path.suffix.lower()}"
        if output in evidence.samples:
            return
        evidence.samples[output] = payload
        evidence.add("sample_images", kind=kind, run=str(run), scope=scope, label=label, image_id=path.stem,
                     width=width, height=height, sha256=sha256(payload).hexdigest(), output=output,
                     source=str(path), provenance=str(proof or marker))
    except ARTIFACT_ERRORS as exc:
        evidence.issue(stage / name, exc)


def select(evidence, stage, pattern, kind, run, scope, label, *, signature_only=False, proof=None):
    if not (stage / "_complete.json").is_file():
        return
    paths = sorted(p for p in stage.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    for path in paths[:evidence.sample_limit]:
        take(evidence, stage, path.relative_to(stage).as_posix(), kind, run, scope, label,
             signature_only=signature_only, proof=proof)


def detector_samples(evidence, run, stage, mode):
    select(evidence, stage, "overlays/*", "annotated_predictions", run.folder, mode,
           f"{run.dataset} {run.experiment} {run.detector} · {run.profile} seed {run.seed} · {mode}",
           proof=stage / "metrics.json")


def collect_samples(evidence):
    for root in map(Path, evidence.roots.get("gan", ())):
        for layout, patterns in (
            ("compare_v1*/*", ("contact*.png",)),
            ("validation/*/*", ("contact*.png",)),
            ("evaluation/*/*", ("preservation*.png", "inspect_low_structure*.png")),
            ("matched_grids/*/*", ("comparison*.png",)),
        ):
            for stage in sorted(root.glob(layout)):
                scope = stage.relative_to(root).as_posix()
                for pattern in patterns:
                    select(evidence, stage, pattern, "gan_examples", root, scope, scope, signature_only=True)
    for root in map(Path, evidence.roots.get("scene", ())):
        for stage, pattern, kind, label in (
            ("review-masks", "sheet_*.jpg", "sam_v1_examples", "V1 SAM mask review"),
            ("review-assets", "sheet_*.jpg", "sam_v2_examples", "V2 cutout anatomy review"),
            ("compare", "comparison_*.jpg", "scene_comparisons", "Published scene V1 and V2 comparison"),
        ):
            select(evidence, root / stage, pattern, kind, root, stage, label)
        collect_rendered(evidence, root)


def collect_rendered(evidence, root):
    compose = root / "compose"
    review = root / "screen" if (root / "screen" / "_complete.json").is_file() else root / "validate"
    if not all((stage / "_complete.json").is_file() for stage in (compose, review)):
        return
    try:
        work = evidence.published(compose, "work.json")
        scenes = evidence.published(review, "items.json")
        positive = sorted((row for row in scenes if row["instances"]), key=lambda row: row["id"])
        # Prefer diversity of background and illumination among the bounded examples.
        seen = set()
        selected = []
        for row in positive:
            key = (row["background"]["id"], row["illumination"])
            if key not in seen:
                selected.append(row)
                seen.add(key)
        for row in selected[:max(1, evidence.sample_limit // 2)]:
            ident = safe_id(row["id"])
            stage = root / "scene-work" / ident
            label = f"{root.name} · {ident} · {row['illumination']}"
            for key in ("image", "overlay")[:evidence.sample_limit]:
                take(evidence, stage, row[key], "scene_examples", root, review.name, label,
                     proof=compose / "work.json", marker_hash=work[ident])
    except ARTIFACT_ERRORS as exc:
        evidence.issue(compose, exc)
