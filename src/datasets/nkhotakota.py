"""Nkhotakota cross-dataset adapter (TODO)."""
from __future__ import annotations

from .base import DatasetAdapter


class NkhotakotaAdapter(DatasetAdapter):
    def build_manifest(self, cfg: dict) -> dict:
        """TODO: implement Nkhotakota metadata joining and period tagging."""
        raise NotImplementedError(
            "NkhotakotaAdapter is a documented placeholder; implementation is TODO"
        )
