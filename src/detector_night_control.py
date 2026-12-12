"""Publish the real-night control as an exact, leakage-checked view of arm F."""

from pathlib import Path

from .demo_artifacts import class_mapping, published_document
from .detector_experiments.__main__ import Runner, prepare_view
from .detector_experiments.registry import training_eligibility, validate_shift
from .detector_experiments.sampling import distribution
from .scene_generation.storage import assert_file, digest, read_json, safe_id, stage_input, write_json


SPLITS = ("train", "val", "test")


def membership(rows):
    return [(row["id"], row["source_sha256"], row["label_sha256"]) for row in rows]


def verify_night_control(control, augmented):
    if any(row["kind"] != "real" for row in control) or sorted(membership(control)) != sorted(
            membership(row for row in augmented if row["kind"] == "real")):
        raise ValueError("N and the real portion of F have different membership")


def verify_control_rows(control, augmented):
    verify_night_control(control["train"], augmented["train"])
    for split in SPLITS:
        original = [{key: value for key, value in row.items() if key != "prepared_image"}
                    for row in augmented[split] if row["kind"] == "real"]
        rebuilt = [{key: value for key, value in row.items() if key != "prepared_image"} for row in control[split]]
        if rebuilt != original:
            raise ValueError(f"F-derived N has changed row order, annotations or provenance in {split}")


class NightControlRunner(Runner):
    """Prepare N without invoking the regular detector sampler."""

    def __init__(self, args, source):
        super().__init__(args)
        self.source = source

    def prepare(self):
        original = Path(self.source["path"])
        source_root = original.parents[4].resolve()
        if self.root.resolve().is_relative_to(source_root) or source_root.is_relative_to(self.root.resolve()):
            raise ValueError("N output must be separate from experiment F")
        source_hash = stage_input(original)
        if source_hash != self.source["sha256"]:
            raise ValueError("Published F preparation changed")
        marker = read_json(original / "_complete.json")
        original_inputs = marker["recipe"]["inputs"]
        composition = published_document(original, "composition.json", marker)
        exclusions = published_document(original, "exclusions.json", marker)
        data = published_document(original, "items.json", marker)
        dataset = self.args.dataset
        annotation = self.dataset_settings["annotation"]
        arm = self.cfg["experiments"][self.args.experiment]
        if (self.args.experiment != "N" or arm != {"real": ["night"]}
                or original.parts[-4:] != ("F", f"seed_{self.args.seed}", self.profile, "prepared")
                or [composition[key] for key in ("dataset", "annotation", "seed", "profile")]
                != [dataset, annotation, self.args.seed, self.profile]
                or composition["arm"].get("real") != ["night"] or composition["arm"].get("synthetic") != "copy_paste"
                or not original_inputs.get("eligibility") or class_mapping(original, marker) != self.classes):
            raise ValueError("N requires a compatible leakage-screened F preparation and class mapping")
        if {split: digest(membership(data[split])) for split in SPLITS} != composition["split_fingerprints"]:
            raise ValueError("F rows do not reconcile with its published split fingerprints")
        if any(row["split"] != split or row["dataset"] != dataset or row["kind"] not in
               ({"real", "scenes"} if split == "train" else {"real"}) for split in SPLITS for row in data[split]):
            raise ValueError("Unexpected dataset, split or augmentation kind in F")

        selected = {split: [row for row in data[split] if row["kind"] == "real"] for split in SPLITS}
        removed = [row["id"] for row in data["train"] if row["kind"] == "scenes"]
        if (not all(selected.values()) or not removed or len(removed) != exclusions["sampled_synthetic"]
                or len(removed) != composition["eligibility"]["sampled_synthetic"]
                or any(row["period"] != "night" for row in selected["train"])):
            raise ValueError("F does not contain the expected real-night and synthetic scene composition")

        held_receipt = exclusions["held_out_fingerprints"]
        split_manifests = original_inputs["split_manifests"]
        if dataset not in held_receipt or split_manifests.keys() != held_receipt.keys():
            raise ValueError("F lacks the full held-out leakage receipt")
        held = []
        for name, expected in sorted(split_manifests.items()):
            assert_file(self.scene["datasets"][name]["split_manifest"], expected)
            rows = [row for row in self.actual(name) if row["split"] in {"val", "test"}]
            current = {split: digest(sorted(membership(row for row in rows if row["split"] == split)))
                       for split in ("val", "test")}
            if current != held_receipt[name]:
                raise ValueError(f"F's held-out inventory changed: {name}")
            held.extend(rows)
        for split in ("val", "test"):
            actual = set(membership(row for row in held if row["dataset"] == dataset and row["split"] == split))
            if not set(membership(selected[split])) <= actual:
                raise ValueError(f"F's sampled {split} rows are outside the established held-out inventory")

        distance = self.cfg["sampling"]["near_duplicate_distance"]
        eligible, _, report = training_eligibility(selected["train"], [], {}, held, distance, self.classes)
        if sorted(membership(eligible)) != sorted(membership(selected["train"])) or report["excluded"]:
            raise ValueError("The exact real-night rows of F fail N's leakage check")
        validate_shift(selected["train"], held, distance)
        lineage = dict(path=str(original), sha256=source_hash, removed_scene_ids=removed)
        report.update(held_out_fingerprints=held_receipt, sampled_synthetic=0, configured_synthetic_quota=None,
                      sampled_held_out_fingerprints=exclusions["sampled_held_out_fingerprints"], derived_from_f=lineage)
        self.inputs.update(derived_from_f=source_hash, inventory=digest(selected), holdout=digest(sorted(membership(held))),
                           split_manifests=split_manifests, eligibility=digest(report))
        signature = digest([self.signature, self.args.experiment, self.inputs])

        def save(temp):
            prepare_view(selected, temp, self.prepared, self.classes, self.cfg["link_mode"])
            for split, rows in selected.items():
                for row in rows:
                    ident = safe_id(row["id"])
                    image = f"images/{split}/{ident}{Path(row['image']).suffix.lower()}"
                    label = f"labels/{split}/{ident}.txt"
                    for relative in (image, label):
                        assert_file(temp / relative, marker["files"][relative])
            verify_control_rows(read_json(temp / "items.json"), data)
            write_json(temp / "exclusions.json", report)
            write_json(temp / "composition.json", dict(
                arm=arm, dataset=dataset, profile=self.profile, seed=self.args.seed, annotation=annotation,
                eligibility=dict(excluded=0, eligible_synthetic=0, sampled_synthetic=0),
                splits={split: distribution(rows, self.classes) for split, rows in selected.items()},
                split_fingerprints={split: digest(membership(rows)) for split, rows in selected.items()},
                derived_from_f=lineage))

        self.publish(self.prepared, signature, save)
