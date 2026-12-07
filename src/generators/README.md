# Generator integration

Implement a teammate-owned generator by subclassing `base.Generator` and
providing `train(cfg)` and `translate(input_dir, output_dir)`.

`translate` must preserve every input image filename exactly and skip unreadable
or missing inputs. Place implementation-specific code in a new module under
`src/generators/` and expose a short CLI or registry entry for
`make_synthetic_dataset.py`. The placeholder classes for CycleGAN, CUT, and
MUNIT must remain separate from the detector pipeline until implemented.
