"""Export the data behind the LaTeX (pgfplots) figures of the manuscript.

    python scripts/export_curve_data.py

Writes CSV files under paper/figures/data/ that the pgfplots figures read with
\\addplot table. Every value comes from a saved project file:

  outputs/runs/<run>/log_history.json        loss, grad_norm, learning_rate (logged every 5 steps)
  runs/detect/yolo26n_dfire/results.csv      YOLO26n train/val losses and metrics (60 epochs)
  outputs/reports/yolo_threshold_sweep.json  validation and test sweep over the scene threshold
  outputs/reports/comparison_*.json          paired accuracy differences with bootstrap intervals

Nothing is typed by hand and no value is smoothed in LaTeX: the running mean
(window of 15 logged points = 75 optimizer steps) is computed here, once.
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

DATA = Path("paper/figures/data")
WINDOW = 15  # logged points; logging_steps = 5, so 75 optimizer steps

# Column name in the CSV for each run. The retime run repeats the language-only
# run with the same seed, so it is drawn as a repeat and never as a seed.
LOSS_RUNS = [("native", "full_e1_native_r8"), ("native2", "full_e1_native_r8_seed2"),
             ("retime", "full_e1_native_r8_retime"), ("vision", "full_e1_visionlora"),
             ("vision2", "full_e1_visionlora_seed2"), ("vision3", "full_e1_visionlora_seed3"),
             ("r512", "full_e1_r512"), ("foldersplit", "full_e1_foldersplit")]
LANGUAGE = ["full_e1_native_r8", "full_e1_native_r8_seed2"]
VISION = ["full_e1_visionlora", "full_e1_visionlora_seed2", "full_e1_visionlora_seed3"]

# (label for the manuscript, comparison file, sign: +1 = a minus b, -1 = b minus a)
# Rows 0-2 and 7-10 compare models evaluated one image at a time; the seed and 512-pixel
# rows compare models that were evaluated with batches of eight on both sides.
EFFECTS = [
    ("Vision+language $-$ base", "comparison_full_e1_visionlora_vs_base_test.json", 1),
    ("Language-only $-$ base", "comparison_full_e1_native_r8_vs_base_test.json", 1),
    ("Vision+language $-$ language-only", "comparison_full_e1_visionlora_vs_full_e1_native_r8_test.json", 1),
    ("Seed 1234 $-$ 3407, vision+language", "comparison_full_e1_visionlora_seed2_b8_vs_full_e1_visionlora_b8_test.json", 1),
    ("Seed 2025 $-$ 3407, vision+language", "comparison_full_e1_visionlora_seed3_b8_vs_full_e1_visionlora_b8_test.json", 1),
    ("Seed 1234 $-$ 3407, language-only", "comparison_full_e1_native_r8_seed2_b8_vs_full_e1_native_r8_b8_test.json", 1),
    ("512-pixel $-$ native, language-only", "comparison_full_e1_r512_b8_vs_full_e1_native_r8_b8_test.json", 1),
    ("Single-image $-$ batched, same model", "comparison_full_e1_visionlora_vs_full_e1_visionlora_b8_test.json", 1),
    ("Vision+language $-$ YOLO26n, default", "comparison_full_e1_visionlora_vs_yolo26n_dfire_test.json", 1),
    ("Vision+language $-$ YOLO26n, tuned", "comparison_full_e1_visionlora_vs_yolo26n_dfire_tuned_test.json", 1),
    ("YOLO26n, tuned $-$ language-only", "comparison_yolo26n_dfire_tuned_vs_full_e1_native_r8_test.json", 1),
]


def load_run(name: str) -> dict:
    history = json.loads((Path("outputs/runs") / name / "log_history.json").read_text(encoding="utf-8"))
    rows = [row for row in history if "loss" in row]
    return {"step": [row["step"] for row in rows], "loss": [row["loss"] for row in rows],
            "grad": [row["grad_norm"] for row in rows], "lr": [row["learning_rate"] for row in rows]}


def smooth(values: list[float], window: int = WINDOW) -> list[float]:
    return [sum(values[max(0, i - window + 1):i + 1]) / len(values[max(0, i - window + 1):i + 1])
            for i in range(len(values))]


def write(name: str, header: list[str], rows: list[list]) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow([f"{value:.5f}" if isinstance(value, float) else value for value in row])
    print("wrote", DATA / name, len(rows), "rows")


def export_runs() -> None:
    runs = {column: load_run(name) for column, name in LOSS_RUNS}
    steps = runs["native"]["step"]
    # The folder-split run trains on its own (smaller) list and ends earlier, so
    # it is written to its own file instead of being padded with missing values.
    same = [column for column, _ in LOSS_RUNS if runs[column]["step"] == steps]
    other = [column for column, _ in LOSS_RUNS if column not in same]
    header = ["step"] + same
    rows = [[steps[i]] + [smooth(runs[column]["loss"])[i] for column in same] for i in range(len(steps))]
    write("vlm_loss.csv", header, rows)
    for column in other:
        run = runs[column]
        write(f"vlm_loss_{column}.csv", ["step", "loss"],
              [[run["step"][i], smooth(run["loss"])[i]] for i in range(len(run["step"]))])

    def band(names: list[str], key: str, stem: str) -> None:
        series = [smooth(load_run(name)[key]) for name in names]
        out = []
        for i in range(len(steps)):
            values = [s[i] for s in series]
            mean = statistics.fmean(values)
            spread = statistics.stdev(values) if len(values) > 1 else 0.0
            out.append([steps[i], mean, mean - spread, mean + spread])
        write(stem, ["step", "mean", "lo", "hi"], out)

    band(LANGUAGE, "loss", "vlm_loss_lang.csv")
    band(VISION, "loss", "vlm_loss_vision.csv")
    band(LANGUAGE, "grad", "vlm_grad_lang.csv")
    band(VISION, "grad", "vlm_grad_vision.csv")

    reference = load_run("full_e1_native_r8")
    write("vlm_lr.csv", ["step", "lr"], [[reference["step"][i], reference["lr"][i]] for i in range(len(steps))])


def export_detector() -> None:
    rows = list(csv.DictReader(Path("runs/detect/yolo26n_dfire/results.csv").open(encoding="utf-8")))
    table = [[int(row["epoch"]), float(row["train/box_loss"]), float(row["val/box_loss"]),
              float(row["train/cls_loss"]), float(row["val/cls_loss"]), float(row["metrics/mAP50(B)"]),
              float(row["metrics/mAP50-95(B)"]), float(row["metrics/precision(B)"]),
              float(row["metrics/recall(B)"])] for row in rows]
    write("yolo_epochs.csv", ["epoch", "trbox", "valbox", "trcls", "valcls", "map50", "map95", "prec", "rec"], table)

    sweep = json.loads(Path("outputs/reports/yolo_threshold_sweep.json").read_text(encoding="utf-8"))
    val = {round(p["threshold"], 4): p for p in sweep["validation_sweep"]}
    test = {round(p["threshold"], 4): p for p in sweep["test_sweep"]}
    rows = [[thr, val[thr]["accuracy"], val[thr]["macro_f1"], test[thr]["accuracy"], test[thr]["macro_f1"]]
            for thr in sorted(val)]
    write("yolo_sweep.csv", ["thr", "vacc", "vf1", "tacc", "tf1"], rows)


def export_effects() -> None:
    for split, stem in (("all", "effects_full.csv"), ("leak_free", "effects_leak.csv")):
        rows = []
        for index, (label, filename, sign) in enumerate(EFFECTS):
            comparison = json.loads((Path("outputs/reports") / filename).read_text(encoding="utf-8"))
            block = comparison[split]
            accuracy = block["paired_bootstrap"]["accuracy"]
            difference = sign * accuracy["difference_a_minus_b"] * 100
            low = min(sign * accuracy["ci95_low"], sign * accuracy["ci95_high"]) * 100
            high = max(sign * accuracy["ci95_low"], sign * accuracy["ci95_high"]) * 100
            excludes_zero = 1 if (low > 0 or high < 0) else 0
            rows.append([index, difference, difference - low, high - difference, excludes_zero])
        write(stem, ["y", "diff", "elo", "ehi", "sig"], rows)
        for flag, suffix in ((1, "sig"), (0, "ns")):
            write(stem.replace(".csv", f"_{suffix}.csv"), ["y", "diff", "elo", "ehi"],
                  [[row[0], row[1], row[2], row[3]] for row in rows if row[4] == flag])
    print("labels, top to bottom:")
    for index, (label, _, _) in enumerate(EFFECTS):
        print(f"  {index:2d}  {label}")


def main() -> int:
    export_runs()
    export_detector()
    export_effects()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
