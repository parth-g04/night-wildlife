"""CPU structure gradients, checkpoint compatibility and semantic diagnostics."""

from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from scripts import gan_external_robustness as external
from scripts import gan_semantic_evaluation as semantic
from gan_geometry import bottom_crop
from gan_v2_data import PoolImage
from gan_v3_structure import animal_mask, constrained_model, structure_loss
from src.scene_generation.storage import checksum, write_csv, write_json


def test_structure_loss_is_nearly_invariant_to_affine_illumination_and_gradients_are_finite():
    torch.manual_seed(3)
    source = torch.rand((1, 3, 48, 48), requires_grad=True)
    night = (.4*source.detach()-.25).requires_grad_()
    aligned = structure_loss(source, night)
    shifted = structure_loss(source, torch.roll(night, 3, dims=-1))
    assert aligned < .01 and shifted > aligned+.1
    shifted.backward()
    assert source.grad is None
    assert torch.isfinite(night.grad).all() and night.grad.abs().sum() > 0


def test_box_mask_matches_native_crop_projection_under_square_resize():
    native = bottom_crop((100, 80), .25)
    square = bottom_crop((100, 80), .25, size=40)
    box = (1, .5, .375, .4, .3)
    projected, retained = native.box(box)
    assert retained == 1
    assert projected == pytest.approx(square.box(box)[0])
    mask = animal_mask([[projected]], 40, 40, "cpu")[0, 0]
    assert mask[20, 20] and not mask[4, 20] and not mask[20, 4]
    assert int(mask.sum()) == 16*16
    with pytest.raises(ValueError, match="one aligned annotation"):
        structure_loss(torch.ones(1, 3, 40, 40), torch.ones(1, 3, 40, 40), animal_weight=1)


class FixtureCycle(torch.nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.generator = torch.nn.Conv2d(3, 3, 1)
        self.loss_names = ["G"]

    def backward_G(self):
        self.fake_B.square().mean().backward()


@pytest.mark.parametrize("string_selection", [False, True], ids=["path", "string-path"])
def test_disabled_model_is_identical_and_constrained_gradient_matches_direct_objective(tmp_path, string_selection):
    assert constrained_model(FixtureCycle, 0., 0.) is FixtureCycle
    opt = SimpleNamespace(direction="AtoB", preprocess="resize", no_flip=True, load_size=256, crop_size=256)
    sample = torch.rand(1, 3, 32, 32)
    standard = FixtureCycle(opt)
    boxes = [[1, .5, .5, .2, .4]]
    selection = tmp_path / "selection.json"
    write_json(selection, {"A": [dict(image="day/image.png", projected_boxes=boxes)]})
    constrained = constrained_model(FixtureCycle, .4, 2., str(selection) if string_selection else selection)(opt)
    assert constrained.load_state_dict(standard.state_dict(), strict=True).missing_keys == []
    assert set(constrained.state_dict()) == set(standard.state_dict())
    expected = standard.generator(sample)
    (expected.square().mean()+.4*structure_loss(sample, expected, [boxes], 2.)).backward()
    constrained.real_A = sample
    constrained.image_paths = ["/stage/trainA/image.png"]
    constrained.fake_B = constrained.generator(sample)
    constrained.backward_G()
    assert torch.allclose(constrained.generator.weight.grad, standard.generator.weight.grad, atol=1e-6)
    assert torch.allclose(constrained.generator.bias.grad, standard.generator.bias.grad, atol=1e-6)
    assert standard.load_state_dict(constrained.state_dict(), strict=True).unexpected_keys == []


def test_semantics_distinguishes_class_disagreement_missing_and_unmatched_predictions():
    truth = [(1, [1, 1, 14, 14]), (0, [20, 20, 45, 45])]
    def det(cls, xyxy, conf):
        return dict(class_id=cls, bbox_xyxy=xyxy, confidence=conf)
    source = [det(1, truth[0][1], .9), det(0, truth[1][1], .8)]
    generated = [det(2, truth[0][1], .5), det(0, [60, 60, 80, 80], .9)]
    counts, animals = semantic.detector_comparison(truth, source, generated)
    assert counts["localized"] == counts["missed"] == counts["unmatched_predictions"] == 1
    assert counts["correct_class"] == counts["class_agreement"] == 0
    assert animals[0]["pair_iou"] == 1 and animals[0]["confidence_delta"] == pytest.approx(-.4)
    assert animals[1]["confidence_delta"] is None
    random = np.random.default_rng(0).integers(0, 255, size=(96, 96), dtype=np.uint8)
    original = Image.fromarray(random)
    changed = random.copy()
    changed[20:55, 20:55] = 0
    measured = semantic.region_structure(original, Image.fromarray(changed), [(1, [20, 20, 55, 55])])
    assert measured["background_edge_correlation"] > measured["animal_region_edge_correlation"]


def test_external_challenge_excludes_training_and_test_overlap(tmp_path):
    sources, manifest = [], tmp_path / "external.csv"
    pool = {}
    for index, split in enumerate(("train_day", "test_day", "")):
        pixels = np.random.default_rng(index).integers(0, 255, size=(72, 72, 3), dtype=np.uint8)
        image = tmp_path / f"external_{index}.png"
        Image.fromarray(pixels).save(image)
        sources.append(dict(id=f"sample_{index}", image=image.name, sha256=checksum(image), source="fixture",
                            license="fixture", capture_domain="wildlife_photo"))
        if split:
            existing = tmp_path / f"pool_{index}.png"
            Image.fromarray(pixels).save(existing)
            entry = PoolImage(split, existing, existing, f"camera_{index}")
            pool[entry.key] = entry
    write_csv(manifest, sources, external.FIELDS)
    selected, rejected = external.independent_inventory(manifest, pool)
    assert [row["id"] for row in selected] == ["sample_2"]
    assert {row["reference"].split("/")[0] for row in rejected} == {"train_day", "test_day"}
