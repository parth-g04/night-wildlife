"""Small manifest adapter interface."""
from __future__ import annotations

from abc import ABC, abstractmethod


class DatasetAdapter(ABC):
    MANIFEST_COLUMNS = [
        "image_id", "file_name", "season", "location", "datetime", "hour",
        "period", "species", "n_animal_boxes",
    ]

    @abstractmethod
    def build_manifest(self, cfg: dict) -> dict:
        """Produce a manifest with MANIFEST_COLUMNS and return summary counts."""
        raise NotImplementedError
