"""Publication figures for the report evidence tables."""

from collections import defaultdict
from pathlib import Path
import re
from textwrap import fill

import matplotlib
from PIL import Image

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .report_evidence import REPORT_ARMS, REPORT_MODELS, grouped
from .scene_generation.storage import digest


MODEL_NAMES = dict(yolov8m="YOLOv8m", fasterrcnn_r50_fpn="Faster R-CNN R50-FPN", rtdetr_l="RT-DETR-L")


class Charts:
    version = matplotlib.__version__

    def __init__(self, output, dpi):
        self.output, self.dpi = output, dpi
        self.products = {}

    def save(self, fig, name, identity, rows):
        parts = [re.sub(r"[^a-zA-Z0-9_-]+", "_", str(part)).strip("_")[:44] for part in identity]
        label = "_".join(parts)[:92]
        filename = f"{name}_{label}_{digest(identity)[:12]}.png"
        fig.tight_layout()
        fig.savefig(self.output / filename, dpi=self.dpi, facecolor="white")
        plt.close(fig)
        self.products[filename] = {"figure": name, "identity": identity,
                                   "sources": sorted({source for row in rows for key, source in row.items()
                                                      if source and (key == "source" or key.endswith("_source")
                                                                     or key in {"sample_manifest", "provenance"})})}

    def bars(self, name, identity, title, xlabel, rows, label, value, limits=None):
        data = [row for row in rows if row.get(value) is not None]
        if not data:
            return
        fig, ax = plt.subplots(figsize=(8.5, max(3, len(data)*.31 + 1.5)))
        ax.barh(range(len(data)), [r[value] for r in data], color="#227288")
        ax.set(yticks=range(len(data)), yticklabels=[label(r) for r in data], title=title, xlabel=xlabel, xlim=limits)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
        self.save(fig, name, identity, data)

    def lines(self, name, identity, title, xlabel, ylabel, rows, key, x, y, *, limits=None):
        if not any(row.get(y) is not None for row in rows):
            return
        fig, ax = plt.subplots(figsize=(9, 5))
        for labels, subset in grouped(rows, key):
            data = sorted(subset, key=lambda row: row[x])
            if any(row.get(y) is not None for row in data):
                ax.plot([r[x] for r in data], [r.get(y) for r in data], label=labels[0],
                        marker="." if len(data) < 35 else None, linewidth=1.5)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel, ylim=limits)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        self.save(fig, name, identity, rows)

    def render(self, tables):
        self.detectors(tables)
        self.gan(tables)
        self.scenes(tables)
        self.sample_plates(tables["sample_images"])

    def detectors(self, tables):
        for (run,), rows in grouped(tables["detector_training"], "run"):
            name = detector_name(rows[0])
            validation = [{**r, "display_metric": ap_label(r["metric"])} for r in rows if "mAP" in r["metric"]]
            losses = [r for r in rows if "loss" in r["metric"].lower()]
            self.lines("trainer_validation", (name, run), f"Training-time validation · {name}\n{rows[0]['evaluator']}",
                       "Epoch", "Average precision", validation, "display_metric", "epoch", "value", limits=(0, 1.02))
            self.lines("trainer_loss", (name, run), f"Detector loss · {name}", "Epoch", "Reported loss",
                       losses, "metric", "epoch", "value")
            if rows[0]["detector"] == "rtdetr_l":
                learning_rates = [r for r in rows if r["metric"].startswith("lr/")]
                self.lines("rtdetr_learning_rate", (name, run), f"RT-DETR learning rate · {name}",
                           "Epoch", "Learning rate", learning_rates, "metric", "epoch", "value")
        self.endpoint_plots(tables["detector_epoch_endpoints"])
        self.trainer_comparisons(tables["detector_epoch_endpoints"])
        self.comparison_plots(tables["detector_comparisons"])
        for (run, mode), rows in grouped(tables["detector_evaluation"], "run", "stage"):
            name = detector_name(rows[0])
            mode_name = mode.replace("_", " ").capitalize()
            rows = [r for r in rows if r["subset"] in {"all", "day", "dusk", "night"}]
            labels = {"all": "Overall", "day": "Day", "dusk": "Dusk", "night": "Night"}
            for metric in ("mAP50", "mAP50-95", "precision", "recall", "f1"):
                self.bars("detector_subsets", (name, mode, metric, run), f"{mode_name} · {name}", metric,
                          rows, lambda r: labels[r["subset"]], metric, (0, 1.02))
        for table in ("detector_per_class", "detector_pr"):
            for (run, mode, subset), rows in grouped(tables[table], "run", "stage", "subset"):
                name = detector_name(rows[0])
                title = f"{mode.replace('_', ' ').capitalize()} · {name} · {subset}"
                if table == "detector_pr":
                    self.lines("detector_pr", (name, mode, subset, run), title, "Recall",
                               "Interpolated precision at IoU 0.50", rows, "species", "recall", "precision",
                               limits=(0, 1.02))
                else:
                    for metric in ("AP50", "AP50-95"):
                        self.bars("detector_per_class", (name, mode, subset, metric, run), title, metric,
                                  rows, lambda r: r["species"], metric, (0, 1.02))
        for (prepared, split, dimension), rows in grouped(tables["dataset_distribution"], "prepared", "split", "dimension"):
            if dimension in {"images", "objects", "negative_images"}:
                continue
            first = rows[0]
            name = f"{first['dataset']} {first['experiment']} {first['profile']} seed {first['seed']}"
            self.bars("dataset", (name, split, dimension, prepared), f"{name} · {split} · {dimension.replace('_', ' ')}",
                      "Count", rows, lambda r: r["label"], "count")
        for (split,), rows in grouped(tables["detector_historical"], "split"):
            self.bars("historical", (split,), f"Historical Ultralytics baseline · {split}", "mAP50–95",
                      rows, lambda r: r["experiment"], "mAP50-95", (0, 1.02))

    def endpoint_plots(self, rows):
        for (run,), items in grouped(rows, "run"):
            scores = [row for row in items if "mAP" in row["metric"]]
            if not any(row[key] is not None for row in scores for key in ("epoch_1", "final")):
                continue
            fig, ax = plt.subplots(figsize=(7.5, 4.4))
            for field, label, offset, color in (("epoch_1", "Epoch 1", -.18, "#227288"),
                                                ("final", f"Final recorded epoch ({items[0]['final_recorded_epoch']})",
                                                 .18, "#b26237")):
                points = [(i + offset, row[field]) for i, row in enumerate(scores) if row[field] is not None]
                if points:
                    x, y = zip(*points)
                    bars = ax.bar(x, y, width=.34, label=label, color=color)
                    ax.bar_label(bars, fmt="%.3f", padding=2)
            name = detector_name(items[0])
            ax.set(xticks=range(len(scores)), xticklabels=[ap_label(row["metric"]) for row in scores],
                   ylim=(0, 1.1), ylabel="Average precision", title=f"Trainer validation · {name}")
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=.2)
            self.save(fig, "detector_epoch_endpoints", (name, run), scores)

    def comparison_plots(self, rows):
        for (comparison, axis, group), items in grouped(rows, "comparison", "axis", "group"):
            field = "experiment" if comparison == "experiment" else "detector"
            variants = REPORT_ARMS if comparison == "experiment" else REPORT_MODELS
            first = items[0]
            subset = "overall" if first["subset"] == "all" else first["subset"]
            stage = first["stage"].replace("_", " ").capitalize()
            context = f"{first['dataset']} · {first['profile']} · seed {first['seed']}"
            if first.get("configured_epochs"):
                context += f" · {first['configured_epochs']} epochs"
            for metric in ("mAP50", "mAP50-95"):
                measured = [row for row in items if row.get(metric) is not None]
                if len({row[field] for row in measured}) < 2:
                    continue
                counts = defaultdict(int)
                for row in measured:
                    counts[row[field]] += 1
                def label(row):
                    tag = MODEL_NAMES.get(row[field], row[field])
                    if "run" not in row:
                        return f"{tag} (unavailable)"
                    return f"{tag} [{digest(row['run'])[:6]}]" if counts[row[field]] > 1 else tag

                names = {row[field] for row in measured}
                for variant in variants:
                    if variant not in names:
                        # An empty bar position records missing evidence without plotting zero.
                        measured.append({field: variant, metric: float("nan")})
                measured.sort(key=lambda row: variants.index(row[field]))
                caption = f"{stage} · {subset} · {MODEL_NAMES.get(axis, axis)}\n{context} · inventory {first['inventory'][:10]}"
                if first.get("comparison_design", "standard") not in ("standard", None):
                    caption += f"\n{first['comparison_design']}"
                self.bars(f"detector_compare_{comparison}", (axis, first["stage"], subset, metric, group), caption,
                          f"COCO {ap_label(metric)}", measured, label, metric, (0, 1.02))

    def trainer_comparisons(self, rows):
        measured = [row for row in rows if row["experiment"] in REPORT_ARMS and row["validation_fingerprint"]
                    and "mAP" in row["metric"] and row["final"] is not None]
        for key, items in grouped(measured, "dataset", "detector", "profile", "seed", "isolation", "evaluator",
                                  "validation_fingerprint", "final_recorded_epoch", "metric"):
            if len({r["experiment"] for r in items}) < 2:
                continue
            dataset, detector, profile, seed, _, evaluator, inventory, epoch, metric = key
            caption = (f"Training-time validation · {MODEL_NAMES[detector]} · epoch {epoch}\n"
                       f"{dataset} · {profile} · seed {seed} · {evaluator} · inventory {inventory[:10]}")
            self.bars("trainer_compare_experiment", (detector, profile, seed, epoch, metric, digest(key)), caption,
                      ap_label(metric), sorted(items, key=lambda row: REPORT_ARMS.index(row["experiment"])),
                      lambda r: f"{r['experiment']} [{digest(r['run'])[:6]}]", "final", (0, 1.02))

    def gan(self, tables):
        comparisons = defaultdict(list)
        for row in tables["gan_checkpoints"]:
            comparisons[row["comparison_group"] or row["source"]].append(row)
        for group, rows in comparisons.items():
            first = rows[0]
            # A paired and unpaired evaluation may both report an epoch. Plot each receipt series separately.
            for metric, label in (("fid", "FID"), ("kid_mean", "KID mean")):
                if not any(row.get(metric) is not None for row in rows):
                    continue
                fig, ax = plt.subplots(figsize=(8.5, 4.8))
                for (run, model), series in grouped(rows, "run", "model"):
                    data = sorted((row for row in series if row.get(metric) is not None), key=lambda r: r["epoch"])
                    if not data:
                        continue
                    name = f"{model} ({short_path(run)})"
                    epochs, scores = [r["epoch"] for r in data], [r[metric] for r in data]
                    ax.plot(epochs, scores, marker="o", linestyle="-" if len(epochs) == len(set(epochs)) else "none",
                            label=name)
                    if metric == "kid_mean":
                        points = [r for r in data if r["kid_std"] is not None and r["kid_std"] >= 0]
                        if points:
                            color = ax.lines[-1].get_color()
                            ax.errorbar([r["epoch"] for r in points], [r[metric] for r in points],
                                        yerr=[r["kid_std"] for r in points], fmt="none", color=color, capsize=3)
                title = f"GAN validation · {first['style'] or 'unknown'} reference · n={first['samples_per_domain']} per domain"
                ylabel = "KID mean (bars show subset SD)" if metric == "kid_mean" else label
                ax.set(title=title, xlabel="Checkpoint epoch", ylabel=ylabel,
                       xticks=sorted({r["epoch"] for r in rows}))
                ax.grid(alpha=.2)
                ax.legend(fontsize=8)
                self.save(fig, f"gan_{metric}", (first["style"], group), rows)
        for (run, segment), rows in grouped(tables["gan_loss"], "run", "segment"):
            points = {pair: index for index, pair in enumerate(sorted({(r["epoch"], r["iteration"]) for r in rows}), 1)}
            plotted = [{**r, "update": points[r["epoch"], r["iteration"]]} for r in rows]
            for family, label, series in (
                ("generator", "Generator adversarial", [r for r in plotted if r["metric"].startswith("G_")]),
                ("discriminator", "Discriminator", [r for r in plotted if r["metric"].startswith("D_")]),
                ("other", "Other recorded terms", [r for r in plotted if not r["metric"].startswith(("G_", "D_"))]),
            ):
                self.lines(f"gan_loss_{family}", (short_path(run), segment, run),
                           f"CycleGAN · {label} loss · {short_path(run)}", "Logged update within segment",
                           "Reported loss", series, "metric", "update", "value")

    def scenes(self, tables):
        summaries = [r for r in tables["sam_quality"] if "asset_id" not in r and "/" not in r["metric"]]
        for (run,), rows in grouped(summaries, "run"):
            self.bars("sam_quality", (Path(run).name, run), f"SAM cutout quality gates · {Path(run).name}",
                      "Published count", rows, sam_label, "value")
        for (run, original), rows in grouped(tables["sam_lineage"], "run", "v1_run"):
            bars = [dict(label="V1 · no structural flags", count=sum(row["v1_structural_flags"] == 0 for row in rows)),
                    dict(label="V2 · passes cutout screening", count=sum(row["v2_eligible"] for row in rows))]
            fig, ax = plt.subplots(figsize=(8.5, 3.4))
            ax.barh([row["label"] for row in bars], [row["count"] for row in bars], color=["#227288", "#b26237"])
            ax.set(xlabel="Cutouts", xlim=(0, len(rows)*1.05), title=f"Same V1 cutouts checked by V2 · n={len(rows)}")
            ax.invert_yaxis()
            self.save(fig, "sam_v1_v2_lineage", (Path(run).name, original, run), rows)
        comparisons = [row for row in tables["scene_comparison"] if row["cohort"] in {"pipeline", "measurable_rendered"}
                       and row["metric"] == row["dimension"]]
        for (run, cohort), rows in grouped(comparisons, "run", "cohort"):
            self.bars("scene_comparison", (Path(run).name, cohort, run),
                      f"Scene V1 and V2 · {cohort.replace('_', ' ')} · {Path(run).name}", "Published count", rows,
                      lambda r: f"{r['version'].upper()}  {r['metric'].replace('_', ' ')}", "value")
        for (run, cohort, species), rows in grouped(tables["scene_assets"], "run", "cohort", "species"):
            if cohort == "review_candidates":
                rows = sorted(rows, key=lambda r: (-r["appearances"], r["asset_id"]))
                self.bars("scene_asset_reuse", (Path(run).name, species, run), f"Review candidate cutouts · {species}",
                          "Instance appearances (top 15)", rows[:15], lambda r: r["asset_id"], "appearances")
        for (run, cohort), rows in grouped(tables["scene_instances"], "run", "cohort"):
            for x, y, group, title, xlabel, ylabel in (
                ("contact_y_fraction", "height_fraction", "species", "Image scale by ground contact",
                 "Vertical contact (fraction of frame)", "Rendered height (fraction of frame)"),
                ("local_luma", "matched_minus_local_luma", "illumination", "Foreground and background luminance",
                 "Local background median (8-bit)", "Harmonized foreground minus background (8-bit)"),
            ):
                data = [r for r in rows if r[x] is not None and r[y] is not None]
                if not data:
                    continue
                fig, ax = plt.subplots(figsize=(8.5, 4.8))
                for (label,), items in grouped(data, group):
                    ax.scatter([r[x] for r in items], [r[y] for r in items], label=label, alpha=.55, s=16)
                if y == "matched_minus_local_luma":
                    ax.axhline(0, color="gray", linewidth=1)
                ax.set(title=f"{title} · {cohort.replace('_', ' ')}", xlabel=xlabel, ylabel=ylabel)
                ax.legend(fontsize=8)
                ax.grid(alpha=.2)
                self.save(fig, f"scene_{x}", (Path(run).name, cohort, run), data)

    def sample_plates(self, rows):
        for (kind, run, scope), images in grouped(rows, "kind", "run", "scope"):
            if kind not in {"annotated_predictions", "scene_examples"}:
                continue
            columns = min(2, len(images))
            height = (len(images)+columns-1)//columns
            fig, axes = plt.subplots(height, columns, figsize=(5.8*columns, 4.3*height), squeeze=False)
            for ax in axes.flat:
                ax.axis("off")
            for ax, row in zip(axes.flat, images):
                with Image.open(self.output / row["output"]) as picture:
                    ax.imshow(picture.convert("RGB"))
                ax.set_title(fill(row["image_id"], width=52), fontsize=9)
            caption = images[0]["label"] if kind == "annotated_predictions" else f"{Path(run).name} · {scope}"
            if kind == "annotated_predictions":
                caption += "\nGreen = ground truth · Orange = predicted"
            fig.suptitle(caption)
            self.save(fig, kind, (Path(run).name, scope, run), images)


def detector_name(row):
    return f"{row['experiment']} {MODEL_NAMES[row['detector']]} · {row['profile']} seed {row['seed']}"


def ap_label(key):
    return "mAP50–95" if "50-95" in key else "mAP50"


def sam_label(row):
    stage = {"segment": "V1 candidates", "asset-quality": "V2 on V1-approved cutouts", "usable-assets": "V2 anatomy review"}
    return f"{stage[row['stage']]} · {row['metric'].replace('_', ' ')}"


def short_path(path):
    return "/".join(Path(path).parts[-3:])
