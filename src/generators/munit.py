"""MUNIT placeholder; intentionally not implemented."""
from __future__ import annotations

from .base import Generator


class MUNIT(Generator):
    def train(self, cfg) -> dict:
        """TODO: plug in MUNIT training and return its output paths."""
        raise NotImplementedError("MUNIT generator is a placeholder")

    def translate(self, input_dir: str | object, output_dir: str | object) -> dict:
        """TODO: translate with MUNIT and preserve input filenames."""
        raise NotImplementedError("MUNIT generator is a placeholder")
