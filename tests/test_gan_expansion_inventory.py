"""Conservative multi-session strip matching and warm-start preflight fixtures."""

import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import gan_expansion_inventory as cli
from scripts import gan_v1_warmstart as warm
from gan_expansion_inventory import POLICY, quantify, shared_geometry, witness_set
from src.scene_generation.storage import checksum


def gray(scene, strip=True):
    frame = np.full((240, 160), scene, dtype=np.uint8)
    if strip:
        frame[228:] = 15
        frame[231:236, 46:112] = 225
    return frame


def test_strip_requires_repeated_geometry_and_distinct_scenes():
    frames = [gray(value) for value in (85, 115, 145, 175)]
    supported = shared_geometry(frames)
    assert supported[0] == .05
    assert supported[2] == [228] * 4
    assert shared_geometry([gray(100)] * 4) is None
    assert shared_geometry([*frames[:3], gray(175, strip=False)]) is None


def test_predeclared_witnesses_cannot_multiply_a_sequence_or_unknown_date():
    samples = [{"filename": f"{index}.png", "split": "train_day"} for index in range(6)]
    meta = {str(i): dict(session_source="sequence", session=f"burst{i//2}",
                        capture_datetime=f"2026-12-{10+i} 10:00:00" if i != 5 else "uncertain") for i in range(6)}
    assert len(witness_set(samples, meta)) == 3
    assert len(witness_set(samples, meta)) < POLICY["minimum_capture_days"]


def test_exclusions_report_aggregates_recoverability_with_original_reason():
    def row(name, reason):
        return dict(split="train_night", filename=f"{name}.png", domain="night_color", reason=reason,
                    heuristic_domain="night_color", location="A", layout="A", dimensions=(160, 240),
                    features={"mean_brightness": 50})

    inventory = [row("a", "unverified_camera_crop"), row("b", "unverified_camera_crop"), row("c", "audit_quarantine")]
    meta = {name: dict(session_source="sequence", session="same-burst") for name in "abc"}
    _, counts = quantify(inventory, meta, [("train_night", "a.png"), ("train_night", "b.png")],
                         [("train_night", "a.png")], [("train_night", "a.png")])
    indexed = {entry["reason"]: entry for entry in counts}
    assert indexed["unverified_camera_crop"]["images"] == 2
    assert indexed["unverified_camera_crop"]["crop_only_upper"] == 2
    assert indexed["unverified_camera_crop"]["recovered_after_duplicates"] == 1
    assert indexed["audit_quarantine"]["recovered_after_duplicates"] == 0


def test_warm_start_probes_all_four_weights_and_rejects_generator_change(tmp_path, monkeypatch):
    source = tmp_path / "weights"
    source.mkdir()
    upstream = tmp_path / "upstream"
    (upstream / "models").mkdir(parents=True)
    (upstream / "models/networks.py").write_text('''
from types import SimpleNamespace
def get_norm_layer(name):
    assert name == "instance"
    return "norm"
class Network:
    def __init__(self, *args, **kwargs):
        assert kwargs["norm_layer"] == "norm"
    def load_state_dict(self, state, strict):
        assert strict and state == {"weight": 1}
    def parameters(self):
        return [SimpleNamespace(numel=lambda: 1)]
ResnetGenerator = NLayerDiscriminator = Network
''', encoding="utf-8")
    loads = []

    def load(path, map_location, weights_only):
        assert map_location == "cpu" and weights_only
        loads.append(path.name)
        return {"weight": 1}

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=load))
    monkeypatch.setattr(warm, "upstream_dir", lambda _: upstream)
    for name in warm.NETWORKS:
        with ZipFile(source / f"40_net_{name}.pth", "w") as stream:
            stream.writestr("state", name)
    cfg = {"paths": {"v1_checkpoints": source}}
    receipts = warm.verify_v1_networks(cfg, checksum(source / "40_net_G_A.pth"))
    assert set(receipts) == set(warm.NETWORKS)
    assert len(loads) == 4
    with pytest.raises(ValueError, match="differs from the baseline"):
        warm.verify_v1_networks(cfg, "changed")
    (source / "40_net_D_B.pth").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="four readable"):
        warm.verify_v1_networks(cfg, checksum(source / "40_net_G_A.pth"))
