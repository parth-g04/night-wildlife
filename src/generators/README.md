# Generator integration

Implement a teammate-owned generator by subclassing `base.Generator` and
providing `train(cfg)` and `translate(input_dir, output_dir)`.

Export geometry and exact output filenames in the translation manifest. Keep
translated files in a dedicated directory and surface unreadable or missing
inputs. `make_synthetic_dataset.py` imports individually reviewed translations
with manifest-mapped labels. The pinned upstream CycleGAN workflow and its
manifest format are described in [Serengeti V2](../../docs/DATASET_V2.md).
