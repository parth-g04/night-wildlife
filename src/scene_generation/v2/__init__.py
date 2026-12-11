"""CPU-only controlled scene generation using reviewed V1 assets."""


def load_generator(config="configs/scene_generation_cross_dataset_v2.yaml", *, profile="pilot", output=None):
    """Load a verified V2 library for repeated app requests without running SAM."""
    from .__main__ import Run, settings

    return Run(settings(config, profile, output)).generator()
