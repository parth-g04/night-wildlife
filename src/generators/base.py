"""Generator interface for external teammate implementations."""
from __future__ import annotations

from abc import ABC, abstractmethod


class Generator(ABC):
    @abstractmethod
    def train(self, cfg) -> dict:
        """Train this generator using values in cfg."""
        raise NotImplementedError

    @abstractmethod
    def translate(self, input_dir: str | object, output_dir: str | object) -> dict:
        """Translate input images; output filenames must equal input filenames."""
        raise NotImplementedError
