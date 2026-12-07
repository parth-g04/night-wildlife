"""CycleGAN placeholder; intentionally not implemented."""
from __future__ import annotations

from .base import Generator


class CycleGAN(Generator):
    def train(self, cfg) -> dict:
        """TODO: plug in CycleGAN training and return its output paths."""
        raise NotImplementedError("CycleGAN generator is a placeholder")

    def translate(self, input_dir: str | object, output_dir: str | object) -> dict:
        """TODO: translate with CycleGAN and preserve input filenames."""
        raise NotImplementedError("CycleGAN generator is a placeholder")
