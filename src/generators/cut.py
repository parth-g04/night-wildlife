"""CUT placeholder; intentionally not implemented."""
from __future__ import annotations

from .base import Generator


class CUT(Generator):
    def train(self, cfg) -> dict:
        """TODO: plug in CUT training and return its output paths."""
        raise NotImplementedError("CUT generator is a placeholder")

    def translate(self, input_dir: str | object, output_dir: str | object) -> dict:
        """TODO: translate with CUT and preserve input filenames."""
        raise NotImplementedError("CUT generator is a placeholder")
