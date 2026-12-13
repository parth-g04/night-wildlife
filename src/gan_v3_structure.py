"""Opt-in source-to-generated structure constraint for the pinned CycleGAN trainer."""

from pathlib import Path

import torch
from torch.nn import functional as F

from gan_v2_data import read_json

UPSTREAM = "2a7afba2895d52556dd5dfe07e8555ef657ced6f"


def normalized_gradients(rgb):
    coefficients = rgb.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)
    gray = (rgb.float()*coefficients.float()).sum(dim=1, keepdim=True)
    origin = gray[..., :-1, :-1]
    gradient = torch.cat((gray[..., :-1, 1:]-origin, gray[..., 1:, :-1]-origin), dim=1)
    energy = gradient.square().sum(dim=1, keepdim=True)
    scale = F.avg_pool2d(energy, 9, stride=1, padding=4, count_include_pad=False).clamp_min(1e-4).sqrt()
    return gradient/scale


def animal_mask(boxes_by_sample, height, width, device):
    y = (torch.arange(height-1, device=device)+.5)/height
    x = (torch.arange(width-1, device=device)+.5)/width
    masks = []
    for boxes in boxes_by_sample:
        mask = torch.zeros((height-1, width-1), dtype=torch.bool, device=device)
        for _, cx, cy, w, h in boxes:
            mask |= ((y >= cy-h/2) & (y < cy+h/2))[:, None] & ((x >= cx-w/2) & (x < cx+w/2))[None, :]
        masks.append(mask)
    return torch.stack(masks).unsqueeze(1)


def structure_loss(source, generated, boxes=None, animal_weight=0.):
    if source.shape != generated.shape or source.ndim != 4 or source.shape[1] != 3:
        raise ValueError("Structure loss requires aligned NCHW RGB pairs")
    expected = normalized_gradients(source.detach())
    predicted = normalized_gradients(generated)
    difference = (predicted-expected).abs().mean(dim=1, keepdim=True)
    if not animal_weight:
        return difference.mean()
    if boxes is None or len(boxes) != len(source):
        raise ValueError("Weighted structure loss requires one aligned annotation list per image")
    weights = 1+animal_weight*animal_mask(boxes, *source.shape[-2:], source.device).float()
    return (difference*weights).sum()/weights.sum()


def constrained_model(upstream_type, weight, animal_weight, selection=None):
    if not weight:
        return upstream_type
    by_filename = {}
    if animal_weight:
        rows = read_json(Path(selection))["A"]
        by_filename = {Path(row["image"]).name: row["projected_boxes"] for row in rows}
        if len(by_filename) != len(rows) or not all(by_filename.values()):
            raise ValueError("The staged day inventory has invalid projected boxes")

    class CycleGANModel(upstream_type):
        def __init__(self, opt):
            super().__init__(opt)
            if (opt.direction, opt.preprocess, opt.no_flip, opt.load_size, opt.crop_size) != ("AtoB", "resize", True, 256, 256):
                raise ValueError("V3 structure loss requires the exact approved square resize and no flips")
            self.loss_names.append("structure_AtoB")

        def backward_G(self):
            boxes = [by_filename[Path(path).name] for path in self.image_paths] if animal_weight else None
            penalty = weight*structure_loss(self.real_A, self.fake_B, boxes, animal_weight)
            self.loss_structure_AtoB = penalty.detach()
            # The penalty depends on the model only through fake_B. Adding its adjoint
            # here is equivalent to adding the scalar penalty to the pinned generator loss.
            gradient, = torch.autograd.grad(penalty, self.fake_B)
            hook = self.fake_B.register_hook(lambda original: original+gradient)
            try:
                super().backward_G()
            finally:
                hook.remove()

    return CycleGANModel


def install(weight, animal_weight, selection):
    from models import cycle_gan_model

    cycle_gan_model.CycleGANModel = constrained_model(cycle_gan_model.CycleGANModel, weight, animal_weight, selection)
