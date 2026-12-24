"""Training-curve, training-loss and detector figures, read from the saved logs.

    python scripts/make_training_figures.py            # outputs/figures/ (report, 150 dpi)
    python scripts/make_training_figures.py --paper    # paper/figures/ (300 dpi)

Sources (no number is typed by hand):
  outputs/runs/<run>/log_history.json        loss, gradient norm and learning rate per logged step
  runs/detect/yolo26n_dfire/results.csv      YOLO26n losses and detection metrics per epoch
  outputs/reports/yolo_threshold_sweep.json  validation and test sweep over the detector threshold

The three plotting functions are imported by scripts/make_paper_figures.py (paper
versions) and by scripts/build_report.py (report versions), so the same curves
are drawn once for every output.
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAVY, ORANGE, GREY, SMOKE = "#1f2a44", "#e8732a", "#6b7280", "#7c9ac8"
GREEN = "#2f6b46"
STYLE = {"font.size": 9, "axes.edgecolor": NAVY, "axes.labelcolor": NAVY, "text.color": NAVY,
         "xtick.color": NAVY, "ytick.color": NAVY, "axes.spines.top": False, "axes.spines.right": False}

# Runs of the main comparison. The retime run repeats the language-only run with
# the same seed, so it is not a second seed; the 512-pixel and folder-split runs
# are ablations and are shown separately.
LANGUAGE = ["full_e1_native_r8", "full_e1_native_r8_seed2"]
VISION = ["full_e1_visionlora", "full_e1_visionlora_seed2", "full_e1_visionlora_seed3"]
ABLATIONS = [("full_e1_native_r8", "reference (seed 3407)", NAVY, "-", 1.2),
             ("full_e1_native_r8_retime", "repeat timing (same seed)", NAVY, "--", 1.0),
             ("full_e1_r512", "512-pixel images", SMOKE, "-", 1.0),
             ("full_e1_foldersplit", "folder split", GREY, "-", 1.0)]
ALL_RUNS = [("full_e1_native_r8", "language-only, seed 3407", NAVY, "-", 1.4),
            ("full_e1_native_r8_seed2", "language-only, seed 1234", SMOKE, "-", 1.0),
            ("full_e1_native_r8_retime", "language-only, repeat timing", NAVY, "--", 0.9),
            ("full_e1_visionlora", "vision+language, seed 3407", ORANGE, "-", 1.4),
            ("full_e1_visionlora_seed2", "vision+language, seed 1234", ORANGE, ":", 1.0),
            ("full_e1_visionlora_seed3", "vision+language, seed 2025", ORANGE, "--", 1.0),
            ("full_e1_r512", "512-pixel images", GREEN, "-", 0.9),
            ("full_e1_foldersplit", "folder split", GREY, "-", 0.9)]


def load_run(name: str) -> dict:
    path = Path("outputs/runs") / name / "log_history.json"
    history = json.loads(path.read_text(encoding="utf-8"))
    rows = [row for row in history if "loss" in row]
    return {"steps": [row["step"] for row in rows],
            "loss": [row["loss"] for row in rows],
            "grad_norm": [row.get("grad_norm", float("nan")) for row in rows],
            "lr": [row.get("learning_rate", float("nan")) for row in rows]}


def smooth(values: list[float], window: int = 15) -> list[float]:
    return [sum(values[max(0, i - window + 1):i + 1]) / len(values[max(0, i - window + 1):i + 1])
            for i in range(len(values))]


def _grid(axis, title: str, xlabel: str | None, ylabel: str) -> None:
    axis.grid(axis="y", linestyle=(0, (2, 3)), linewidth=0.5, alpha=0.5)
    axis.set_title(title, loc="left", fontsize=8.5)
    if xlabel:
        axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)


def _family_band(axis, names: list[str], color: str, label: str, key: str = "loss",
                 transform=smooth, log: bool = False) -> None:
    runs = [load_run(name) for name in names]
    steps = runs[0]["steps"]
    series = [transform(run[key]) for run in runs]
    mean = [statistics.fmean(values) for values in zip(*series)]
    spread = [statistics.stdev(values) if len(values) > 1 else 0.0 for values in zip(*series)]
    for values in series:
        axis.plot(steps, values, color=color, linewidth=0.5, alpha=0.35)
    low = [m - s for m, s in zip(mean, spread)]
    high = [m + s for m, s in zip(mean, spread)]
    axis.fill_between(steps, low, high, color=color, alpha=0.16, linewidth=0)
    axis.plot(steps, mean, color=color, linewidth=1.4, label=label)
    if log:
        axis.set_yscale("log")
    return steps, mean


# ------------------------------------------------------------------ main curves
def plot_training_curves(path: Path, dpi: int = 300) -> None:
    """Four panels: loss by configuration, repeats and ablations, learning rate, gradient norm."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.7))

        # A: loss of the two configurations, spread over training seeds
        steps, _ = _family_band(axes[0, 0], LANGUAGE, NAVY, f"language-only ({len(LANGUAGE)} seeds)")
        _family_band(axes[0, 0], VISION, ORANGE, f"vision+language ({len(VISION)} seeds)")
        for names, color, va, shift in ((LANGUAGE, NAVY, "top", -0.02), (VISION, ORANGE, "bottom", 0.02)):
            runs = [smooth(load_run(name)["loss"]) for name in names]
            last = statistics.median([statistics.fmean(v) for v in zip(*runs)][-20:])
            axes[0, 0].text(steps[-1] * 0.985, last + shift, f"{last:.2f}", color=color,
                            fontsize=7.5, ha="right", va=va, weight="bold",
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.8})
        axes[0, 0].set_ylim(0.15, 1.02)
        axes[0, 0].set_xlim(0, steps[-1] + 30)
        axes[0, 0].legend(fontsize=6.8, frameon=False, loc="upper right")
        _grid(axes[0, 0], "A   Training loss by configuration", None, "training loss (running mean)")
        axes[0, 0].text(0.99, 0.03, "labels: median of last 100 steps", transform=axes[0, 0].transAxes,
                        ha="right", va="bottom", fontsize=6.2, color=GREY)

        # B: repeats and ablations against the reference
        for name, label, color, style, width in ABLATIONS:
            run = load_run(name)
            axes[0, 1].plot(run["steps"], smooth(run["loss"]), color=color, linestyle=style,
                            linewidth=width, label=label)
        axes[0, 1].set_ylim(0.15, 1.02)
        axes[0, 1].legend(fontsize=6.5, frameon=False, loc="upper right")
        _grid(axes[0, 1], "B   Repeats and ablations", None, "training loss (running mean)")

        # C: learning-rate schedule, identical in every run
        reference = load_run("full_e1_native_r8")
        rate = [value * 1e4 for value in reference["lr"]]
        axes[1, 0].plot(reference["steps"], rate, color=NAVY, linewidth=1.3)
        axes[1, 0].set_xlim(0, reference["steps"][-1] + 30)
        axes[1, 0].set_ylim(0, max(rate) * 1.25)
        axes[1, 0].text(0.99, 0.95, rf"peak ${max(rate):.1f}\times10^{{-4}}$, identical in every run",
                        transform=axes[1, 0].transAxes, ha="right", va="top", fontsize=6.5, color=GREY)
        _grid(axes[1, 0], "C   Learning-rate schedule", "optimizer step", r"learning rate ($\times 10^{-4}$)")

        # D: gradient norm on a log scale
        steps, _ = _family_band(axes[1, 1], LANGUAGE, NAVY, "language-only", key="grad_norm", log=True)
        _family_band(axes[1, 1], VISION, ORANGE, "vision+language", key="grad_norm", log=True)
        for names, color, va, factor in ((LANGUAGE, NAVY, "top", 0.80), (VISION, ORANGE, "bottom", 1.25)):
            runs = [smooth(load_run(name)["grad_norm"]) for name in names]
            median = statistics.median([statistics.fmean(v) for v in zip(*runs)])
            axes[1, 1].text(steps[-1] * 0.985, median * factor, f"{median:.2f}", color=color,
                            fontsize=7.5, ha="right", va=va, weight="bold",
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.8})
        axes[1, 1].set_xlim(0, steps[-1] + 30)
        axes[1, 1].set_yticks([0.2, 0.5, 1, 2, 5, 10])
        axes[1, 1].set_yticklabels(["0.2", "0.5", "1", "2", "5", "10"])
        axes[1, 1].set_ylim(0.15, 12)
        axes[1, 1].legend(fontsize=6.5, frameon=False, loc="upper right")
        _grid(axes[1, 1], "D   Gradient norm (log scale)", "optimizer step", "gradient norm (running mean)")

        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print("wrote", path)


# ------------------------------------------------------- standalone loss figure
def plot_training_loss(path: Path, dpi: int = 150) -> None:
    """One panel with every training run, smoothed, for the report and the slides."""
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(7.2, 3.6))
        reference = load_run("full_e1_native_r8")
        axis.plot(reference["steps"], reference["loss"], color=SMOKE, linewidth=0.5, alpha=0.45,
                  label="reference, logged values")
        for name, label, color, style, width in ALL_RUNS:
            run = load_run(name)
            axis.plot(run["steps"], smooth(run["loss"]), color=color, linestyle=style,
                      linewidth=width, label=label)
        axis.set_ylim(0.15, 1.02)
        axis.set_xlim(0, reference["steps"][-1] + 30)
        axis.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper right")
        _grid(axis, "Training loss, one epoch (running mean over 15 logged points)", "optimizer step",
              "training loss")
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print("wrote", path)


# ------------------------------------------------------------ detector baseline
def plot_detector_curves(path: Path, dpi: int = 300) -> None:
    """Three panels: YOLO26n losses, detection metrics and the threshold sweep."""
    table = Path("runs/detect/yolo26n_dfire/results.csv")
    sweep_path = Path("outputs/reports/yolo_threshold_sweep.json")
    if not table.is_file() or not sweep_path.is_file():
        print("skipped detector curves: missing results.csv or threshold sweep")
        return
    rows = list(csv.DictReader(table.open(encoding="utf-8")))
    epochs = [int(row["epoch"]) for row in rows]
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))

    def column(name: str) -> list[float]:
        return [float(row[name]) for row in rows]

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))

        axes[0].plot(epochs, column("train/box_loss"), color=NAVY, linewidth=1.1, label="box, train")
        axes[0].plot(epochs, column("val/box_loss"), color=NAVY, linewidth=1.0, linestyle="--", label="box, validation")
        axes[0].plot(epochs, column("train/cls_loss"), color=ORANGE, linewidth=1.1, label="class, train")
        axes[0].plot(epochs, column("val/cls_loss"), color=ORANGE, linewidth=1.0, linestyle="--", label="class, validation")
        axes[0].set_ylim(0.5, 2.15)
        axes[0].legend(fontsize=5.8, frameon=False, loc="upper right", ncol=2)
        _grid(axes[0], "A   Detector losses", "epoch", "loss")

        axes[1].plot(epochs, column("metrics/mAP50(B)"), color=NAVY, linewidth=1.3, label="mAP at 0.5")
        axes[1].plot(epochs, column("metrics/mAP50-95(B)"), color=ORANGE, linewidth=1.3, label="mAP at 0.5-0.95")
        axes[1].plot(epochs, column("metrics/precision(B)"), color=SMOKE, linewidth=1.0, label="precision")
        axes[1].plot(epochs, column("metrics/recall(B)"), color=GREY, linewidth=1.0, label="recall")
        axes[1].set_ylim(0.12, 0.85)
        axes[1].legend(fontsize=5.8, frameon=False, loc="lower right", ncol=2)
        _grid(axes[1], "B   Detection metrics (validation)", "epoch", "score")

        for key, field, color, style, label in (("validation_sweep", "accuracy", NAVY, "-", "validation accuracy"),
                                                ("test_sweep", "accuracy", NAVY, ":", "test accuracy"),
                                                ("validation_sweep", "macro_f1", ORANGE, "-", "validation macro-F1"),
                                                ("test_sweep", "macro_f1", ORANGE, ":", "test macro-F1")):
            points = sweep[key]
            axes[2].plot([p["threshold"] for p in points], [p[field] for p in points],
                         color=color, linestyle=style, linewidth=1.1, label=label)
        chosen, old = sweep["chosen_threshold"], sweep["old_threshold"]
        axes[2].axvline(chosen, color=ORANGE, linestyle="--", linewidth=0.9, label=f"chosen {chosen:g}")
        axes[2].axvline(old, color=GREY, linestyle="--", linewidth=0.9, label=f"default {old:g}")
        axes[2].set_xlim(0.03, 0.92)
        axes[2].set_ylim(0.10, 1.0)
        axes[2].legend(fontsize=5.6, frameon=True, facecolor="white", edgecolor="none",
                       framealpha=0.9, loc="lower left", ncol=1)
        _grid(axes[2], "C   Threshold sweep", "confidence threshold", "scene accuracy / macro-F1")

        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print("wrote", path)


def plot_effects(path: Path, dpi: int = 300) -> None:
    """Forest plot of the paired accuracy differences (PNG twin of curves_effects.tex)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_curve_data import EFFECTS

    data = Path("paper/figures/data")

    def rows(name: str) -> list[dict]:
        with (data / name).open(encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    labels = [label.replace("$-$", "\u2212") for label, _, _ in EFFECTS]
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(7.4, 3.2))
        for name, face, label in (("effects_full_sig.csv", NAVY, "interval excludes zero"),
                                  ("effects_full_ns.csv", "white", "interval includes zero")):
            table = rows(name)
            x = [float(row["diff"]) for row in table]
            y = [int(row["y"]) for row in table]
            low = [float(row["elo"]) for row in table]
            high = [float(row["ehi"]) for row in table]
            axis.errorbar(x, y, xerr=[low, high], fmt="o", markersize=4, color=NAVY,
                          markerfacecolor=face, markeredgecolor=NAVY, elinewidth=0.9, capsize=0,
                          label=label, zorder=3)
        for separator in (2.5, 5.5, 7.5):
            axis.axhline(separator, color="#b8bfcc", linestyle=(0, (3, 3)), linewidth=0.7, zorder=1)
        axis.axvline(0, color=NAVY, linestyle=(0, (4, 3)), linewidth=0.8, zorder=1)
        axis.set_yticks(range(len(labels)), labels, fontsize=7)
        axis.invert_yaxis()
        axis.set_xlim(-4, 56)
        axis.set_xticks(range(0, 51, 10))
        axis.set_xlabel("paired accuracy difference, percentage points (A \u2212 B)")
        axis.grid(axis="x", linestyle=(0, (2, 3)), linewidth=0.5, alpha=0.5)
        axis.set_title("Paired accuracy differences, full test set", loc="left", fontsize=8.5)
        axis.legend(fontsize=6.5, frameon=True, facecolor="white", edgecolor="none",
                    loc="center right", bbox_to_anchor=(1.0, 0.42))
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print("wrote", path)


def main() -> int:
    paper = "--paper" in __import__("sys").argv
    folder = Path("paper/figures") if paper else Path("outputs/figures")
    dpi = 300 if paper else 150
    plot_training_curves(folder / ("fig_training_curves.png" if paper else "training_curves.png"), dpi=dpi)
    if paper:
        plot_detector_curves(folder / "fig_detector.png", dpi=dpi)
        plot_effects(folder / "fig_effects.png", dpi=dpi)
    else:
        plot_training_loss(folder / "training_loss.png", dpi=dpi)
        plot_effects(folder / "effects.png", dpi=dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
