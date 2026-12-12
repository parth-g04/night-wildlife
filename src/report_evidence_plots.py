"""Publication figures for the report evidence tables."""

from collections import defaultdict
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .report_evidence import grouped
from .scene_generation.storage import digest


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
                                                      if key in {"source", "inference_source", "sample_manifest"}
                                                      and source})}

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

    def detectors(self, tables):
        for (run,), rows in grouped(tables["detector_training"], "run"):
            name = detector_name(rows[0])
            validation = [r for r in rows if r["metric"].startswith("metrics/") or "mAP" in r["metric"]]
            losses = [r for r in rows if "loss" in r["metric"].lower()]
            self.lines("trainer_validation", (name, run), f"Training-time validation · {name}\n{rows[0]['evaluator']}",
                       "Epoch", "Score", validation, "metric", "epoch", "value", limits=(0, 1.02))
            self.lines("trainer_loss", (name, run), f"Detector loss · {name}", "Epoch", "Reported loss",
                       losses, "metric", "epoch", "value")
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
            self.lines("gan_loss", (short_path(run), segment, run), f"CycleGAN training loss · {short_path(run)}",
                       "Logged update within segment", "Reported loss", plotted, "metric", "update", "value")

    def scenes(self, tables):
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


def detector_name(row):
    return f"{row['experiment']} {row['detector']} · {row['profile']} seed {row['seed']}"


def short_path(path):
    return "/".join(Path(path).parts[-3:])
