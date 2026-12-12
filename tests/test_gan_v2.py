"""Geometry, strict provenance, and small end-to-end GAN workflow fixtures."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from export_gan_data import export_gan_data
from gan_geometry import Geometry, bottom_crop, letterbox, read_boxes
from gan_v2_audit import audit
from gan_v2_cycle import diverse_sample, infer, source_rows
from gan_v2_data import (DOMAINS, load_v2, pool_index, read_csv, read_json, write_csv,
                         write_json)
from gan_v2_quality import select_evaluation
from make_synthetic_dataset import make_synthetic_dataset, sha256
from prepare_gan_v2 import prepare, verify_prepared


class GeometryTests(unittest.TestCase):
    def test_crop_clips_normalizes_and_reports_retained_area(self):
        geo = bottom_crop((100, 100), .10)
        box, ratio = geo.box((2, .5, .90, .20, .10))
        self.assertAlmostEqual(ratio, .5)
        self.assertEqual(box[0], 2)
        self.assertAlmostEqual(box[2], .875/.90)
        self.assertAlmostEqual(box[4], .05/.90)
        self.assertEqual(geo.box((2, .5, .96, .20, .04)), (None, 0.0))

    def test_asymmetric_crop_resize_and_padding_are_composed(self):
        geo = Geometry((100, 80), (10, 10, 90, 70), (40, 30), (4, 7), (64, 64))
        box, fraction = geo.box((0, .5, .5, .2, .25))
        self.assertEqual(box, (0, 24/64, 22/64, 10/64, 10/64))
        self.assertEqual(fraction, 1)
        output = geo.apply(Image.new("RGB", (100, 80), "white"))
        self.assertEqual(output.getpixel((3, 7)), (0, 0, 0))
        self.assertEqual(output.getpixel((4, 7)), (255, 255, 255))

    def test_letterbox_uses_actual_scaled_size_and_odd_offset(self):
        geo = letterbox(Image.new("RGB", (300, 99)), 256)
        self.assertEqual(geo.resized, (256, 84))
        self.assertEqual(geo.offset, (0, 86))
        odd = letterbox(Image.new("RGB", (31, 41)), 256)
        self.assertEqual(odd.offset, (112, 107))
        self.assertAlmostEqual(odd.box((0, .5, .5, 1, 1))[0][1], 127.5/256)

    def test_diversity_selection_is_reproducible_and_covers_rare_classes(self):
        rows = [dict(image=str(i), class_ids=[i % 3], location=str(i % 4)) for i in range(18)]
        first = diverse_sample(rows, 6, 42)
        self.assertEqual(first, diverse_sample(list(reversed(rows)), 6, 42))
        self.assertEqual({row["class_ids"][0] for row in first}, {0, 1, 2})
        self.assertGreaterEqual(len({row["location"] for row in first}), 2)


class FixtureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.processed = self.root / "processed"
        self.pool = self.processed / "serengeti" / "pool"
        self.paths = dict(pool=self.pool, subset=self.root / "subset.csv", candidates=self.root / "candidates",
                          dataset=self.root / "dataset", results=self.root / "results",
                          crop_rules=self.root / "crops.yaml", illumination_review=self.root / "review.csv",
                          camera_layouts=self.root / "layouts.csv",
                          v1_checkpoints=self.root / "v1", v1_dataset=self.root / "v1_dataset",
                          upstream=self.root / "upstream")
        frames = {
            "train_day": [("day", "A", .4), ("crop_loss", "A", .95)],
            "train_night": [("ir", "B", .4), ("color", "C", .4)],
            "val_day": [("validation", "D", .4), ("validation2", "D", .4)],
            "val_night": [("val_ir", "E", .4), ("val_ir2", "E", .4)],
            "test_day": [("test", "F", .4)],
        }
        rows = []
        for group, entries in frames.items():
            split, period = group.split("_")
            for stem, location, center in entries:
                target = self.pool / group / "images" / f"{stem}.jpg"
                label = self.pool / group / "labels" / f"{stem}.txt"
                target.parent.mkdir(parents=True, exist_ok=True)
                label.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (120, 100), "gray").save(target)
                label.write_text(f"0 .5 {center} .1 .08\n", encoding="utf-8")
                rows.append(dict(split=split, period=period, location=location, file_name=target.name))
        write_csv(self.paths["subset"], rows, ["split", "period", "location", "file_name"])
        domains = {"day": ["day", "crop_loss"], "night_ir": ["ir"], "night_color": ["color"]}
        for domain, split in DOMAINS.items():
            write_csv(self.paths["candidates"] / f"{domain}.csv",
                      (dict(split=split, filename=f"{stem}.jpg") for stem in domains.get(domain, [])),
                      ["split", "filename"])
        self.config_file = self.root / "gan.yaml"
        self.config_file.write_text(yaml.safe_dump(dict(
            paths={key: str(p) for key, p in self.paths.items()}, classes_file=str(ROOT / "configs/classes.yaml"),
            seed=42, min_retained_box_area=.8, audit_samples_per_group=1, cycle_gan=dict(commit="fixture"),
        )), encoding="utf-8")
        self.cfg = load_v2(self.config_file)
        self.legacy_cfg = {"_root": self.root, "_paths": {"processed": self.processed}}

    def approve(self):
        rules = {f"{location}:120x100": dict(bottom_fraction=.10, reviewer="fixture reviewer", evidence="fixture")
                 for location in "ABCDE"}
        self.paths["crop_rules"].write_text(yaml.safe_dump({"layouts": rules}), encoding="utf-8")
        assignments = [("train_day", "day", "day"), ("train_day", "crop_loss", "day"),
                       ("train_night", "ir", "night_ir"), ("train_night", "color", "night_color"),
                       ("val_night", "val_ir", "night_ir"), ("val_night", "val_ir2", "night_ir")]
        write_csv(self.paths["illumination_review"],
                  (dict(split=split, filename=f"{stem}.jpg", domain=domain, reviewer="fixture reviewer",
                        annotations_complete="yes") for split, stem, domain in assignments),
                  ["split", "filename", "domain", "reviewer", "annotations_complete"])

    def test_preflight_cli_audit_only_and_approved_prepare(self):
        subprocess.run([sys.executable, str(ROOT / "scripts/gan_v2.py"), "--config", str(self.config_file),
                        "preflight", "--local"], check=True, capture_output=True)
        prepare(self.cfg)
        dataset = self.paths["dataset"]
        self.assertFalse(dataset.exists())
        report = audit(self.cfg)
        crop_rows = list(read_csv(report / "crop_impact.csv", ["affected_boxes"]))
        self.assertTrue(any(row["fully_removed_boxes"] == "1.0" for row in crop_rows))
        self.assertTrue(list((report / "overlays").glob("*.png")))
        self.assertTrue(list((report / "crops").glob("*.png")))
        self.approve()
        prepare(self.cfg)
        prepare(self.cfg)
        manifest = verify_prepared(dataset)
        self.assertEqual({row["domain"] for row in manifest}, {"day", "night_ir", "night_color"})
        self.assertTrue(all(row["split"].startswith("train_") for row in manifest))
        self.assertTrue(all(row["geometry"]["crop"] == [0, 0, 120, 90] for row in manifest))
        self.assertEqual(read_boxes(dataset / "day/labels/day.txt", 5)[0][2], .4444444444)
        rejected = list(read_csv(dataset / "rejected.csv", ["filename", "reason"]))
        self.assertEqual([(row["filename"], row["reason"]) for row in rejected], [("crop_loss.jpg", "box_area_loss")])
        with Image.open(self.pool / "train_day/images/day.jpg") as image:
            self.assertEqual(image.size, (120, 100))

    def test_priority_review_requires_explicit_crop_and_frame_approvals(self):
        from gan_priority_review import CROP_FIELDS, FRAME_FIELDS, build_review, ingest
        from gan_v2_cycle import ranked_validation

        review = build_review(self.cfg, self.root / "review", 8, 8, 8)
        rows = read_json(review / "inventory.json")
        self.assertFalse(any(row["split"].startswith("test_") for row in rows))
        self.assertTrue(all(row["proposed_crop"] == 0 for row in rows if row["layout"] == "A:120x100"))
        frames = self.root / "decisions.csv"
        crops = self.root / "crops.csv"
        write_csv(crops, [dict(layout=row, bottom_fraction=0, reviewer="fixture", evidence="sheet")
                          for row in sorted({row["layout"] for row in rows})], CROP_FIELDS)
        allowed = {("train_day", "day.jpg"): "day", ("train_night", "ir.jpg"): "night_ir",
                   ("val_day", "validation.jpg"): "day", ("val_night", "val_ir.jpg"): "night_ir"}
        decisions = [dict(split=split, filename=name, domain=domain, reviewer="fixture", annotations_complete="yes")
                     for (split, name), domain in allowed.items()]
        write_csv(frames, decisions, FRAME_FIELDS)
        summary = ingest(self.cfg, review, frames, crops, self.root / "verified")
        self.assertIsNone(summary["preferred_domain"])
        cfg = {**self.cfg, "verified_review_only": True, "paths": {**self.cfg["paths"],
               "illumination_review": self.root / "verified/illumination_review.csv",
               "crop_rules": self.root / "verified/crop_rules.yaml"}}
        self.assertEqual([row.image.name for row in ranked_validation(cfg, pool_index(cfg))], ["validation.jpg"])
        prepare(cfg, style="ir")
        self.assertEqual(len(verify_prepared(cfg["paths"]["dataset"], required=("day", "night_ir"))), 2)
        stale = self.pool / "train_day/labels/day.txt"
        stale.write_text("0 .5 .5 .1 .08\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed after review"):
            ingest(self.cfg, review, frames, crops, self.root / "stale")

    def test_scalable_review_preserves_manual_decisions_and_filters_held_out_duplicates(self):
        from gan_priority_review import build_review, filter_duplicates

        output = build_review(self.cfg, self.root / "scalable", 2000, 400, 2000, scalable=True)
        entries = read_json(output / "inventory.json")
        self.assertTrue((output / "index.html").is_file())
        self.assertTrue(list((output / "frames").glob("*.jpg")))
        self.assertTrue(any("ambiguous_illumination" in row["flags"] for row in entries))
        decisions = list(read_csv(output / "frame-decisions.template.csv", ("domain", "reviewer")))
        self.assertTrue(all(not row["domain"] and not row["reviewer"] for row in decisions))
        # The fixture images are the same grey frame across locations and splits.
        selected, rejected = filter_duplicates(pool_index(self.cfg), [dict(split="train_day", filename="day.jpg")])
        self.assertFalse(selected)
        self.assertEqual(rejected[0]["reference"], "test_day/test.jpg")

    def test_rejects_location_overlap_missing_labels_and_filename_collisions(self):
        subset = self.paths["subset"]
        original = subset.read_text(encoding="utf-8")
        subset.write_text(original.replace("val,day,D,", "val,day,A,"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Locations cross"):
            pool_index(self.cfg)
        subset.write_text(original, encoding="utf-8")
        label = self.pool / "train_day/labels/day.txt"
        label.rename(label.with_name("other.txt"))
        with self.assertRaisesRegex(ValueError, "missing labels"):
            pool_index(self.cfg)
        label.with_name("other.txt").rename(label)
        Image.new("RGB", (120, 100)).save(self.pool / "train_day/images/day.png")
        with self.assertRaisesRegex(ValueError, "Filename collision"):
            pool_index(self.cfg)

    def test_export_and_suffix_import_with_review_and_rotated_geometry_rejection(self):
        exported = export_gan_data(self.legacy_cfg, "fixture", 256)
        export = Path(exported["root"])
        manifest = export / "manifest.json"
        fake = self.root / "translated" / "day_fake.png"
        fake.parent.mkdir()
        Image.new("RGB", (256, 256)).save(fake)
        review = self.root / "preservation.csv"

        def approve_fake():
            write_csv(review, [dict(generated_name=fake.name, sha256=sha256(fake),
                                    decision="accept", reviewer="fixture")],
                      ["generated_name", "sha256", "decision", "reviewer"])

        approve_fake()
        goal = self.pool / "train_synth_fixture"
        mappings = read_json(manifest)
        write_json(manifest, [*mappings, mappings[0]])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            make_synthetic_dataset(self.legacy_cfg, "fixture", fake.parent, manifest, review)
        write_json(manifest, mappings)
        Image.new("RGB", (128, 256)).save(fake)
        approve_fake()
        with self.assertRaisesRegex(ValueError, "geometry"):
            make_synthetic_dataset(self.legacy_cfg, "fixture", fake.parent, manifest, review)
        self.assertFalse(goal.exists())
        Image.new("RGB", (256, 256)).save(fake)
        approve_fake()
        row = next(row for row in mappings if row["generated_name"] == fake.name)
        label = export / row["input_label"]
        original = label.read_bytes()
        label.unlink()
        with self.assertRaises(FileNotFoundError):
            make_synthetic_dataset(self.legacy_cfg, "fixture", fake.parent, manifest, review)
        label.write_bytes(original)
        result = make_synthetic_dataset(self.legacy_cfg, "fixture", fake.parent, manifest, review)
        self.assertEqual(result, {"used": 1, "rejected": 0})
        output = goal / "labels/day_fake.txt"
        self.assertEqual(output.read_bytes(), original)
        self.assertNotAlmostEqual(read_boxes(output, 5)[0][2], .4)

    def test_inference_artifact_and_verified_metric_sampling_without_gpu(self):
        self.approve()
        pool = pool_index(self.cfg)
        entries = [item for item in pool.values() if item.pool == "val_day"]
        rows = list(source_rows(self.cfg, entries, 64, None))
        checkpoint = self.root / "10_net_G_A.pth"
        checkpoint.write_text("fixture checkpoint", encoding="utf-8")
        out = self.paths["results"] / "inference"

        def fake_upstream(cfg, script, args, logfile, seed):
            self.assertEqual(script, "test.py")
            self.assertEqual(args[args.index("--model_suffix") + 1], "_A")
            inputs = args[args.index("--dataroot") + 1]
            files = args[args.index("--results_dir") + 1] / "generator/inference_10/images"
            files.mkdir(parents=True)
            for source in inputs.iterdir():
                for suffix in ("_real", "_fake"):
                    Image.new("RGB", (64, 64), "gray").save(files / f"{source.stem}{suffix}.png")

        def link_as_copy(path, target):
            path.write_bytes(Path(target).read_bytes())

        with patch("gan_v2_cycle.require_cuda"), patch("gan_v2_cycle.upstream_run", fake_upstream), \
                patch.object(Path, "symlink_to", link_as_copy):
            result = infer(self.cfg, rows, 64, checkpoint, out)
            self.assertEqual(len(result), 2)
            source = pool[("train_day", "day.jpg")]
            training = self.paths["results"] / "train-inference"
            records = infer(self.cfg, list(source_rows(self.cfg, [source], 64, {})), 64, checkpoint, training)
        record, = records
        decisions = [dict(row, reviewer="fixture", decision="accept") for row in csv.DictReader(
                     (training / "preservation_review_template.csv").read_text().splitlines())]
        self.assertEqual(decisions[0]["review_token"], record["review_token"])
        decision_file = training / "decision.csv"
        write_csv(decision_file, decisions, tuple(decisions[0]))
        source.label.write_text("0 .5 .45 .1 .08\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Reviewed input or label has changed"):
            make_synthetic_dataset(self.legacy_cfg, "v2_fixture", training / "fake", training / "manifest.json",
                                   decision_file, partial=True)
        generated, real = select_evaluation(self.cfg, "ir", out, 2, pool)
        self.assertEqual({row["split"] for row in generated}, {"val_day"})
        self.assertEqual({row["split"] for row in real}, {"val_night"})
        with self.assertRaisesRegex(ValueError, "balanced samples"):
            select_evaluation(self.cfg, "color", out, 2, pool)
        self.assertTrue(all(p.name.endswith("_fake.png") for p in (out / "fake").iterdir()))
        self.assertEqual(len(list(csv.DictReader((out / "photometry.csv").read_text().splitlines()))), 4)


if __name__ == "__main__":
    unittest.main()
