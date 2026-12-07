"""Snapshot Serengeti manifest adapter."""
from __future__ import annotations

from .base import DatasetAdapter
from ..build_manifest import build_manifest


class SerengetiAdapter(DatasetAdapter):
    def build_manifest(self, cfg: dict) -> dict:
        return build_manifest(cfg)
