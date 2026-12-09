"""YOLO box parsing and pixel-space crop/resize/pad transforms."""
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def images_in(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Image directory missing: {folder}")
    images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    unique_stems(images)
    return images


def unique_stems(paths):
    index = {}
    for path in paths:
        stem = path.stem.casefold()
        if stem in index:
            raise ValueError(f"Filename collision: {index[stem]} and {path}")
        index[stem] = path
    return index


def read_boxes(path, class_count):
    boxes = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, *values = line.split()
            cls = int(cls)
            x, y, w, h = map(float, values)
            if not 0 <= cls < class_count or not all(map(isfinite, (x, y, w, h))):
                raise ValueError
            # Existing pool labels are rounded to six decimal places.
            if (not 0 <= x <= 1 or not 0 <= y <= 1 or w <= 0 or h <= 0
                    or min(x-w/2, y-h/2) < -1e-6 or max(x+w/2, y+h/2) > 1+1e-6):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Invalid YOLO box at {path}:{number}: {line}") from exc
        boxes.append((cls, x, y, w, h))
    return boxes


def write_boxes(path, boxes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{cls} {x:.10f} {y:.10f} {w:.10f} {h:.10f}\n"
                            for cls, x, y, w, h in boxes), encoding="utf-8")


@dataclass(frozen=True)
class Geometry:
    original: tuple
    crop: tuple                 # left, top, right, bottom in original pixels
    resized: tuple              # width, height after resizing the crop
    offset: tuple               # x, y of resized crop on output canvas
    output: tuple               # canvas width, height

    def __post_init__(self):
        w, h = self.original
        left, top, right, bottom = self.crop
        rw, rh = self.resized
        x, y = self.offset
        ow, oh = self.output
        if not (0 <= left < right <= w and 0 <= top < bottom <= h
                and rw > 0 and rh > 0 and 0 <= x <= ow-rw and 0 <= y <= oh-rh):
            raise ValueError(f"Invalid image geometry: {self}")

    def as_dict(self):
        return asdict(self)

    def apply(self, image, resample=Image.Resampling.LANCZOS):
        if image.size != tuple(self.original):
            raise ValueError(f"Source dimensions changed: {image.size} != {self.original}")
        cropped = image.crop(tuple(self.crop))
        scaled = cropped.resize(tuple(self.resized), resample) if cropped.size != tuple(self.resized) else cropped
        if tuple(self.output) == scaled.size:
            return scaled
        canvas = Image.new("RGB", tuple(self.output))
        canvas.paste(scaled, tuple(self.offset))
        return canvas

    def box(self, box):
        cls, x, y, w, h = box
        iw, ih = self.original
        left, top, right, bottom = self.crop
        rw, rh = self.resized
        ox, oy = self.offset
        ow, oh = self.output
        x1, x2 = max(0, (x-w/2)*iw), min(iw, (x+w/2)*iw)
        y1, y2 = max(0, (y-h/2)*ih), min(ih, (y+h/2)*ih)
        cx1, cx2 = max(left, x1), min(right, x2)
        cy1, cy2 = max(top, y1), min(bottom, y2)
        if cx1 >= cx2 or cy1 >= cy2:
            return None, 0.0
        retained = min(1.0, (cx2-cx1)*(cy2-cy1) / ((x2-x1)*(y2-y1)))
        sx, sy = rw / (right-left), rh / (bottom-top)
        return (cls, (ox + ((cx1+cx2)/2-left)*sx)/ow,
                (oy + ((cy1+cy2)/2-top)*sy)/oh, (cx2-cx1)*sx/ow, (cy2-cy1)*sy/oh), retained


def bottom_crop(dimensions, fraction, size=None):
    if not 0 <= fraction < 1:
        raise ValueError(f"Invalid crop fraction: {fraction}")
    w, h = dimensions
    bottom = h - round(h * fraction)
    output = (size, size) if size is not None else (w, bottom)
    return Geometry(dimensions, (0, 0, w, bottom), output, (0, 0), output)


def letterbox(image, size):
    # Use PIL's thumbnail rounding, including its no-upscale behavior.
    resized = image.copy()
    resized.thumbnail((size, size), Image.Resampling.LANCZOS)
    w, h = image.size
    rw, rh = resized.size
    return Geometry(image.size, (0, 0, w, h), (rw, rh),
                    ((size-rw)//2, (size-rh)//2), (size, size))
