import csv
import logging
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_manifest import period_from_hour, species_join
from make_synthetic_dataset import make_synthetic_dataset
from prepare_yolo import bbox_to_yolo
from select_subset import load_class_map, split_locations


class PipelineDummyTests(unittest.TestCase):
    def test_species_join_and_fallback(self):
        doc = {
            "categories": [{"id": 1, "name": "elephant"}],
            "images": [{"id": "i1", "file_name": "S1/i1.JPG"}],
            "annotations": [{"image_id": "i1", "category_id": 1}],
        }
        by_id, by_name = species_join(doc)
        self.assertEqual(by_id["i1"], ["elephant"])
        self.assertEqual(by_name["S1/i1.JPG"], ["elephant"])

    def test_period_boundaries(self):
        self.assertEqual(period_from_hour(5), "night")
        self.assertEqual(period_from_hour(6), "dusk")
        self.assertEqual(period_from_hour(7), "day")
        self.assertEqual(period_from_hour(17), "day")
        self.assertEqual(period_from_hour(18), "dusk")
        self.assertEqual(period_from_hour(19), "night")

    def test_bbox_conversion_absolute_and_normalized(self):
        absolute = bbox_to_yolo([100, 50, 200, 100], 1000, 500, 2)
        self.assertEqual(absolute, "2 0.200000 0.200000 0.200000 0.200000")
        normalized = bbox_to_yolo([0.1, 0.2, 0.3, 0.4], 1000, 500, 3)
        self.assertEqual(normalized, "3 0.250000 0.400000 0.300000 0.400000")
        self.assertIsNone(bbox_to_yolo([20, 20, 0, 10], 100, 100, 0))

    def test_location_disjoint_splits(self):
        train, val, test = split_locations(["A", "B"], ["C", "D", "E", "F"], seed=42)
        self.assertEqual(train, {"A", "B"})
        self.assertTrue(val.isdisjoint(test))
        self.assertTrue(train.isdisjoint(val))
        self.assertTrue(train.isdisjoint(test))
        self.assertEqual(len(val) + len(test), 4)
        with self.assertRaises(ValueError):
            split_locations(["A"], ["A", "B"], seed=42)

    def test_class_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "classes.yaml"
            path.write_text(
                "elephant:\n  - elephant\nantelope:\n  - impala\n",
                encoding="utf-8",
            )
            cfg = {"subset": {"classes_file": str(path)}, "_root": Path(tmp)}
            mapping = load_class_map(cfg)
            self.assertEqual(mapping["elephant"], "elephant")
            self.assertEqual(mapping["impala"], "antelope")

    def test_make_synthetic_dataset_copies_label_by_stem(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            train_day = processed / "serengeti" / "pool" / "train_day"
            translated = root / "translated"
            (train_day / "labels").mkdir(parents=True)
            translated.mkdir(parents=True)
            (train_day / "labels" / "image001.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )
            Image.new("RGB", (32, 32), "white").save(translated / "image001.jpg")
            cfg = {
                "_root": root,
                "_paths": {"processed": processed, "results": root / "results"},
            }
            result = make_synthetic_dataset(cfg, "dummy", translated)
            output = train_day.parent / "train_synth_dummy"
            self.assertEqual(result["used"], 1)
            self.assertTrue((output / "images" / "image001.jpg").is_file())
            self.assertTrue((output / "labels" / "image001.txt").is_file())
            for handler in logging.getLogger("make_synthetic_dataset").handlers:
                handler.close()
            logging.getLogger("make_synthetic_dataset").handlers.clear()


if __name__ == "__main__":
    unittest.main()
