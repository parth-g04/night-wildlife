"""Regression checks for illumination comparisons and milestone supervision."""

from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from PIL import Image
import pytest

from scripts import gan_illumination_diagnostic as diagnostic
from scripts import gan_stage_checkpoint as gate
from src.scene_generation.storage import publish, read_json, write_json


def test_diagnostic_separates_no_op_darkening_and_output_colour():
    day = Image.new("RGB", (48, 48), (155, 160, 120))
    no_op = diagnostic.image_metrics(day, day)
    assert no_op["rgb_mae"] == 0 and no_op["unchanged_pixels_pct"] == 100
    blackout = diagnostic.image_metrics(Image.new("RGB", day.size), day)
    assert blackout["mean_luminance_delta"] < -100 and blackout["near_black_pct"] == 100
    swapped = diagnostic.image_metrics(Image.new("RGB", day.size, (120, 160, 155)), day)
    assert swapped["blue_chromaticity"] > swapped["red_chromaticity"]
    assert sum(swapped["luminance_histogram_8bit"]) == 48**2


def test_milestone_interrupts_only_after_complete_set_and_preserves_schedule(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    base = tmp_path / "results/gan_auto/study/training/staged"
    run = base / "results/runs/v2_color_full"
    model = run / "checkpoints/v2_color_full"
    model.mkdir(parents=True)
    recipe = dict(epochs=[25, 25], save_every=5, exploratory_admission={"protocol": "image-only"})
    for path, name in ((base / "recipe", "run.json"), (run / "checkpoint-receipts/5", "checkpoint.json")):
        with publish(path, "fixture") as stage:
            write_json(stage / name, recipe)
    commands = []
    interrupts = []

    class FakeChild:
        pid = 321
        returncode = None

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def poll(self):
            return self.returncode

        def wait(self):
            self.returncode = -2
            return self.returncode

    def launch(command, cwd, start_new_session):
        assert cwd == tmp_path and start_new_session is True
        commands.append(command)
        return FakeChild()

    def write_checkpoint(_):
        assert not interrupts
        for name in gate.NETWORKS:
            with ZipFile(model / f"5_net_{name}.pth", "w") as stream:
                stream.writestr("network", name)

    monkeypatch.setattr(gate.subprocess, "Popen", launch)
    monkeypatch.setattr(gate, "sleep", write_checkpoint)
    monkeypatch.setattr(gate.os, "killpg", lambda pid, sig: interrupts.append((pid, sig)), raising=False)
    monkeypatch.setattr(gate, "model_checkpoint", lambda *_: (recipe, run, model / "5_net_G_A.pth"))
    args = SimpleNamespace(study_id="study", run_id="staged", dataset_id="balanced_v1", admission_id="explore",
                           benchmark_id="bench", pairs=126, count=10, until_epoch=5)
    gate.train_to_checkpoint(args)
    assert commands[0][-3:] == ["--epochs", "25", "25"]
    assert interrupts == [(321, gate.signal.SIGINT)]
    report, = (base / "milestones").glob("*/milestone.json")
    assert read_json(report)["epoch"] == 5
    with pytest.raises(FileExistsError, match="already exists"):
        gate.train_to_checkpoint(args)
