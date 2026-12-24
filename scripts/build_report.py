"""Build the report tables and figures from saved metrics. No number is typed by hand.

    python scripts/build_report.py

Reads outputs/metrics/*.json, outputs/reports/comparison_*.json, the leak
analysis and outputs/experiments.json, and writes:

    outputs/report/summary.md      tables copied from the metric files
    outputs/report/tables/*.csv    the same tables for a spreadsheet
    outputs/figures/*.png          confusion matrices, per-class F1, loss curves

Only steps that have finished appear. Missing experiments are listed as
"not run", never filled in.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

METRICS = Path("outputs/metrics")
REPORTS = Path("outputs/reports")
RUNS = Path("outputs/runs")
TABLES = Path("outputs/report/tables")
FIGURES = Path("outputs/figures")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def ci(block: dict, key: str) -> str:
    interval = block.get(key)
    if not interval:
        return "n/a"
    return f"[{fmt(interval['low'])}, {fmt(interval['high'])}]"


def scene_table(metrics_by_model: dict[str, dict], subset: str) -> tuple[list[str], list[dict]]:
    headers = ["Model", "N", "Accuracy (95% CI)", "Macro-F1 (95% CI)", "Invalid outputs",
               "Fire recall (95% CI)", "Fire FPR (95% CI)", "Smoke recall (95% CI)", "Smoke FPR (95% CI)",
               "Fire boxes P/R @IoU0.5", "Smoke boxes P/R @IoU0.5"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    rows = []
    for name, metrics in metrics_by_model.items():
        block = metrics.get(subset)
        if not block or "scene_classification" not in block:
            continue
        scene = block["scene_classification"]
        scene_ci = block.get("scene_confidence_intervals_95", {})
        loc = block.get("localization", {}).get("0.5", {})
        fire, smoke = block.get("fire_flag", {}), block.get("smoke_flag", {})
        fci, sci = block.get("fire_flag_confidence_intervals_95", {}), block.get("smoke_flag_confidence_intervals_95", {})
        cells = [
            name, str(block["n"]),
            f"{fmt(scene['accuracy'])} {ci(scene_ci, 'accuracy')}", f"{fmt(scene['macro_f1'])} {ci(scene_ci, 'macro_f1')}",
            str(scene["invalid_predictions"]),
            f"{fmt(fire.get('recall'))} {ci(fci, 'recall')}", f"{fmt(fire.get('false_positive_rate'), 4)} {ci(fci, 'false_positive_rate')}",
            f"{fmt(smoke.get('recall'))} {ci(sci, 'recall')}", f"{fmt(smoke.get('false_positive_rate'), 4)} {ci(sci, 'false_positive_rate')}",
            f"{fmt(loc.get('fire', {}).get('precision'))} / {fmt(loc.get('fire', {}).get('recall'))}",
            f"{fmt(loc.get('smoke', {}).get('precision'))} / {fmt(loc.get('smoke', {}).get('recall'))}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
        rows.append({"subset": subset, "model": name, "n": block["n"], "accuracy": scene["accuracy"],
                     "macro_f1": scene["macro_f1"], "invalid_outputs": scene["invalid_predictions"],
                     "accuracy_ci95_low": scene_ci.get("accuracy", {}).get("low"), "accuracy_ci95_high": scene_ci.get("accuracy", {}).get("high"),
                     "macro_f1_ci95_low": scene_ci.get("macro_f1", {}).get("low"), "macro_f1_ci95_high": scene_ci.get("macro_f1", {}).get("high"),
                     **{f"{flag}_{k}": block.get(f"{flag}_flag", {}).get(k) for flag in ("fire", "smoke")
                        for k in ("recall", "precision", "false_positive_rate", "f1")},
                     **{f"box_{cls}_{k}_iou50": loc.get(cls, {}).get(k) for cls in ("fire", "smoke") for k in ("precision", "recall")}})
    return lines, rows


def per_class_rows(metrics_by_model: dict[str, dict], subset: str) -> list[dict]:
    rows = []
    for name, metrics in metrics_by_model.items():
        block = metrics.get(subset)
        if not block or "scene_classification" not in block:
            continue
        for label, values in block["scene_classification"]["per_class"].items():
            rows.append({"subset": subset, "model": name, "scene_label": label, **values})
    return rows


def confusion_markdown(metrics: dict, subset: str) -> list[str]:
    scene = metrics[subset]["scene_classification"]
    labels = scene["confusion_matrix_labels"]
    lines = ["| truth \\ predicted | " + " | ".join(labels) + " |", "|" + "---|" * (len(labels) + 1)]
    for label, row in zip(labels, scene["confusion_matrix_rows_truth_cols_pred"]):
        lines.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
    return lines


def comparisons_section() -> tuple[list[str], list[dict]]:
    lines = ["## Paired comparisons", "",
             "A minus B on images both models were run on. 'CI excludes 0' marks differences whose 95% interval does not contain zero.", ""]
    rows: list[dict] = []
    paths = sorted(REPORTS.glob("comparison_*_*.json"))
    if not paths:
        lines += ["No paired comparison has been run yet.", ""]
    for path in paths:
        report = load_json(path)
        lines += [f"### {report['a']} (A) vs {report['b']} (B), {report['n']} images", "",
                  "| Subset | Metric | A - B | 95% CI | CI excludes 0 | A correct only | B correct only | McNemar p |",
                  "|---|---|---|---|---|---|---|---|"]
        for subset in ("all", "leak_free"):
            block = report.get(subset)
            if not block:
                continue
            for metric, values in block["paired_bootstrap"].items():
                if not isinstance(values, dict):
                    continue
                lines.append(f"| {subset} | {metric} | {fmt(values['difference_a_minus_b'], 4)} | "
                             f"[{fmt(values['ci95_low'], 4)}, {fmt(values['ci95_high'], 4)}] | "
                             f"{fmt(values['ci_excludes_zero'])} | {block['correct_a_only']} | {block['correct_b_only']} | "
                             f"{block['mcnemar_exact_p']:.3g} |")
                rows.append({"comparison": f"{report['a']}_vs_{report['b']}", "subset": subset, "metric": metric, **values,
                             "mcnemar_exact_p": block["mcnemar_exact_p"]})
        lines.append("")
    return lines, rows


def training_section() -> tuple[list[str], list[dict]]:
    lines = ["## Training runs", "", "| Run | Steps | Examples | Minutes | First loss | Last loss | Median loss, second half | Peak VRAM (GB) | Trainable params |",
             "|---|---|---|---|---|---|---|---|---|"]
    rows = []
    registry = Path("outputs/experiments.json")
    runs = load_json(registry) if registry.is_file() else []
    for run in sorted(runs, key=lambda r: r.get("created_utc", "")):
        result = run.get("result", {})
        loss = result.get("loss", {})
        cells = [run["run_id"], str(result.get("optimizer_steps")), str(result.get("examples_seen")),
                 fmt(result.get("seconds", 0) / 60 if result.get("seconds") else None, 1),
                 fmt(loss.get("first_logged_loss"), 4), fmt(loss.get("last_logged_loss"), 4),
                 fmt(loss.get("median_second_half_loss"), 4),
                 fmt(result.get("gpu_memory", {}).get("peak_allocated_gb"), 2),
                 fmt(run.get("lora", {}).get("r")) + " rank LoRA"]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
        rows.append({"run_id": run["run_id"], "kind": run.get("kind"), "model": run.get("model"), **{k: v for k, v in result.items() if k != "reload_inference"}})
    if not runs:
        lines.append("| _no training run recorded yet_ | | | | | | | | |")
    return lines + [""], rows


def figures(metrics_by_model: dict[str, dict]) -> list[str]:
    made = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as error:  # figures are optional; tables are always written
        return [f"_Figures skipped: matplotlib unavailable ({type(error).__name__})._"]
    FIGURES.mkdir(parents=True, exist_ok=True)
    navy, orange = "#1f2a44", "#e8732a"
    plt.rcParams.update({"font.size": 9})
    for name, metrics in metrics_by_model.items():
        for subset in ("all", "leak_free"):
            block = metrics.get(subset)
            if not block or "scene_classification" not in block:
                continue
            scene = block["scene_classification"]
            labels = scene["confusion_matrix_labels"]
            # "invalid" is a prediction category only: drop its empty truth row
            matrix = scene["confusion_matrix_rows_truth_cols_pred"][:len(labels) - 1]
            fig, axis = plt.subplots(figsize=(5.2, 4.4), dpi=150)
            image = axis.imshow(matrix, cmap="Oranges")
            axis.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
            axis.set_yticks(range(len(labels)), labels)
            for i, row in enumerate(matrix):
                for j, value in enumerate(row):
                    axis.text(j, i, str(value), ha="center", va="center", fontsize=8,
                              color="white" if value > max(map(max, matrix)) * 0.6 else navy)
            axis.set_xlabel("predicted scene"); axis.set_ylabel("true scene")
            axis.set_title(f"{name}: {subset} (n={block['n']})", color=navy)
            fig.tight_layout()
            path = FIGURES / f"confusion_{name}_{subset}.png"
            fig.savefig(path); plt.close(fig)
            made.append(str(path).replace("\\", "/"))
    models = [n for n, m in metrics_by_model.items() if "all" in m and "scene_classification" in m["all"]]
    if models:
        classes = list(metrics_by_model[models[0]]["all"]["scene_classification"]["per_class"])
        fig, axis = plt.subplots(figsize=(7, 3.6), dpi=150)
        width = 0.8 / max(1, len(models))
        for k, name in enumerate(models):
            values = [metrics_by_model[name]["all"]["scene_classification"]["per_class"][c]["f1"] for c in classes]
            axis.bar([i + k * width for i in range(len(classes))], values, width, label=name)
        axis.set_xticks([i + width * (len(models) - 1) / 2 for i in range(len(classes))], classes, rotation=15)
        axis.set_ylim(0, 1); axis.set_ylabel("F1"); axis.legend(fontsize=7); axis.set_title("Scene-class F1, full test set", color=navy)
        fig.tight_layout(); path = FIGURES / "per_class_f1.png"; fig.savefig(path); plt.close(fig)
        made.append(str(path).replace("\\", "/"))
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from make_training_figures import plot_training_curves, plot_effects, plot_training_loss
        for function, name in ((plot_training_loss, "training_loss.png"), (plot_training_curves, "training_curves.png"),
                               (plot_effects, "effects.png")):
            path = FIGURES / name
            function(path, dpi=150)
            made.append(str(path).replace("\\", "/"))
    except Exception as error:  # figures are optional; tables are always written
        made.append(f"_Training figures skipped ({type(error).__name__})._")
    return made


def main() -> int:
    metrics_by_model = {path.name.removesuffix("_test.json"): load_json(path)
                        for path in sorted(METRICS.glob("*_test.json"))}
    lines = ["# ForFire experiment report", "",
             "Generated automatically from saved metric files. Every number below is copied from a file in `outputs/`; nothing is typed by hand.", "",
             "Model outputs are predictions that require human verification.", ""]
    if not metrics_by_model:
        lines += ["No evaluation has finished yet.", ""]
    table_rows: list[dict] = []
    per_class: list[dict] = []
    for subset, title in (("all", "Full test set"), ("leak_free", "Leak-free subset")):
        table, rows = scene_table(metrics_by_model, subset)
        if len(table) > 2:
            lines += [f"## {title}", "", *table, ""]
            table_rows += rows
            per_class += per_class_rows(metrics_by_model, subset)
    lines += ["Scene 'invalid' means the output did not follow the JSON schema and counts as an error.", "",
              "Box columns are precision / recall of one-to-one matched boxes at IoU 0.5. They are not mAP.", ""]
    have_confusion = [n for n, m in metrics_by_model.items() if "all" in m and "scene_classification" in m["all"]]
    if have_confusion:
        lines += ["## Confusion matrices (full test set)", ""]
        for name in have_confusion:
            lines += [f"**{name}**", "", *confusion_markdown(metrics_by_model[name], "all"), ""]
    comparison_lines, comparison_rows = comparisons_section()
    training_lines, training_rows = training_section()
    leak = sorted(REPORTS.glob("leak_inflation_*.json"))
    lines += training_lines + comparison_lines
    if leak:
        lines += ["## Leak inflation analysis", ""]
        for path in leak:
            report = load_json(path)
            lines += [f"**{report['clean_model']} (event-aware split) vs {report['leaky_model']} (folder split)**, "
                      f"{report['n']} test images, {report['n_seen_by_leaky_model']} seen by the folder-split model", "",
                      "| Group | N | Event-split accuracy | Folder-split accuracy | Accuracy difference (95% CI) | McNemar p |",
                      "|---|---|---|---|---|---|"]
            for group, block in report["groups"].items():
                acc = block["clean_minus_leaky"]["accuracy"]
                lines.append(f"| {group} | {block['n']} | {fmt(block['clean']['accuracy'])} | {fmt(block['leaky']['accuracy'])} | "
                             f"{fmt(acc['difference_a_minus_b'], 4)} [{fmt(acc['ci95_low'], 4)}, {fmt(acc['ci95_high'], 4)}] | {block['mcnemar_exact_p']:.3g} |")
            lines.append("")
    else:
        lines += ["## Leak inflation analysis", "", "Not run yet.", ""]
    made = figures(metrics_by_model)
    if made:
        lines += ["## Figures", ""] + [f"- `{p}`" for p in made] + [""]
    TABLES.mkdir(parents=True, exist_ok=True)
    write_csv(TABLES / "scene_and_flag_metrics.csv", table_rows)
    write_csv(TABLES / "per_class_metrics.csv", per_class)
    write_csv(TABLES / "paired_comparisons.csv", comparison_rows)
    write_csv(TABLES / "training_runs.csv", training_rows)
    Path("outputs/report").mkdir(parents=True, exist_ok=True)
    Path("outputs/report/summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Models in report: {', '.join(metrics_by_model) or 'none'}")
    print(f"Report: outputs/report/summary.md   Tables: {TABLES}   Figures: {len(made)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
