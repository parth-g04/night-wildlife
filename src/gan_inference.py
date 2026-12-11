"""Importable CycleGAN inference for trusted local checkpoints."""
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
V1_CHECKPOINT = ROOT / "results/gan_checkpoints/serengeti_cyclegan_full/40_net_G_A.pth"


def open_rgb(image):
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    with Image.open(image) as decoded:
        return decoded.convert("RGB")


class NightTranslator:
    """Load once, then call translate with a PIL image, upload, or image path."""

    def __init__(self, checkpoint=V1_CHECKPOINT, *, upstream=ROOT / "external/cyclegan",
                 device="cpu", version="v1", size=256, bottom_fraction=0):
        import torch
        from torchvision.transforms import Normalize, ToTensor

        if version not in {"v1", "v2"} or (version == "v1" and (size != 256 or bottom_fraction)):
            raise ValueError("V1 requires its original 256px resize with no crop")
        if size < 32 or size % 4 or not 0 <= bottom_fraction < 1:
            raise ValueError("Invalid CycleGAN input size or crop fraction")
        checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        network = Path(upstream).expanduser() / "models/networks.py"
        if not network.is_file():
            raise FileNotFoundError(f"CycleGAN network implementation missing: {network}")
        spec = spec_from_file_location("_night_wildlife_cyclegan_networks", network)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        self.torch = torch
        self.device = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu")
                                   if device == "auto" else device)
        self.size = size
        self.bottom_fraction = bottom_fraction
        self.lock = Lock()
        self.to_tensor = ToTensor()
        self.normalize = Normalize((.5,) * 3, (.5,) * 3)
        self.model = module.ResnetGenerator(3, 3, 64, norm_layer=module.get_norm_layer("instance"),
                                            use_dropout=False, n_blocks=9)
        with checkpoint.open("rb") as stream:
            checksum = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            state = torch.load(stream, map_location="cpu", weights_only=True)
        # Upstream saves unwrapped state dicts. Accept DDP/DataParallel prefixes too.
        self.model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
        self.model.eval().requires_grad_(False).to(self.device)
        self.metadata = dict(model="CycleGAN ResNet-9 G_A", version=version, direction="AtoB",
                             checkpoint=str(checkpoint), sha256=checksum,
                             epoch=checkpoint.name.split("_", 1)[0], device=str(self.device),
                             size=size, bottom_fraction=bottom_fraction, resampling="bicubic")

    def preprocess(self, image):
        rgb = open_rgb(image)
        if self.bottom_fraction:
            bottom = rgb.height - round(rgb.height * self.bottom_fraction)
            if bottom < 1:
                raise ValueError("Crop removes the entire uploaded image")
            rgb = rgb.crop((0, 0, rgb.width, bottom))
        return rgb.resize((self.size, self.size), Image.Resampling.BICUBIC)

    def translate_batch(self, images):
        with self.lock:
            return self._translate_batch(images)

    def _translate_batch(self, images):
        torch = self.torch
        with torch.inference_mode():
            batch = torch.stack([self.normalize(self.to_tensor(self.preprocess(img))) for img in images])
            result = self.model(batch.to(self.device)).cpu().float()
            if not torch.isfinite(result).all():
                raise RuntimeError("Generator produced nonfinite pixels")
            pixels = ((result.permute(0, 2, 3, 1).numpy() + 1) / 2 * 255).clip(0, 255)
            return [Image.fromarray(array) for array in pixels.astype(np.uint8)]

    def translate(self, image):
        return self.translate_batch([image])[0], self.metadata.copy()
