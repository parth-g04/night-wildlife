"""Count verified cutout supply by native class and illumination before rendering."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import json

from .common import resolve_repo_path
from .demo_artifacts import published_document
from .scene_generation.storage import read_json


def scene_inventory(root, source_run=None):
    def items(stage, base=root):
        path = base / stage
        return published_document(path, "items.json", read_json(path / "_complete.json"))

    masks = items("asset-quality")
    accepted = root / "usable-assets" / "_complete.json"
    reviewed = items("usable-assets") if accepted.is_file() else {}
    groups = defaultdict(list)
    for row in masks:
        groups[row["category"], row["illumination"]].append(row)
    candidates = defaultdict(dict)
    if source_run:
        approved = {row["id"] for row in masks}
        for row in items("segment", source_run):
            location = row["source"]["location"]
            key = row["class"], row["source"]["illumination"]
            if (row["id"] not in approved and row["source"]["split"] == "train"
                    and not row["quality"]["flags"]):
                candidates[key].setdefault(row["source"]["image_id"], {"id": row["id"], "location": location})
    result = []
    for category, illumination in product(("antelope", "big_cat", "elephant", "hyena", "jackal"), ("ir", "rgb")):
        rows = groups[category, illumination]
        unreviewed = list(candidates[category, illumination].values())
        result.append(dict(category=category, illumination=illumination, v1_approved=len(rows),
                           automatic_pass=sum(row["eligible"] for row in rows),
                           potential_additional_sources=len(unreviewed) if source_run else None,
                           possible_review_examples=unreviewed[:8],
                           distinct_anatomy_approved=(len({row["source_image_id"] for row in rows if row["id"] in reviewed})
                                                      if accepted.is_file() else None),
                           automatic_reasons=dict(Counter(reason for row in rows for reason in row["reasons"]))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source-run", type=Path, help="Identify structurally unflagged V1 candidates for human review")
    args = parser.parse_args()
    print(json.dumps(scene_inventory(resolve_repo_path(args.run),
                                     resolve_repo_path(args.source_run) if args.source_run else None), indent=2))


if __name__ == "__main__":
    main()
