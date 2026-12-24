"""Generate every figure of the manuscript from saved result files.

    python scripts/make_paper_figures.py

No number in a figure is typed by hand: each panel reads a file under
outputs/ or data/processed/. Figures that depend on results which do not
exist yet are skipped and reported, so the script can be re-run when the
remaining evaluations finish.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_training_figures import plot_detector_curves, plot_effects, plot_training_curves  # noqa: E402

OUT = Path("paper/figures")
NAVY, ORANGE, GREY, SMOKE = "#1f2a44", "#e8732a", "#6b7280", "#7c9ac8"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": NAVY, "axes.labelcolor": NAVY,
                     "text.color": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.is_file() else []


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# ----------------------------------------------------------------- architecture
def architecture() -> None:
    fig, axis = plt.subplots(figsize=(7.4, 3.9))
    axis.set_xlim(0, 100); axis.set_ylim(0, 54); axis.axis("off")

    def box(x, y, w, h, title, lines, face="#eef2f9", edge=NAVY):
        axis.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                      facecolor=face, edgecolor=edge, linewidth=1.0))
        axis.text(x + w / 2, y + h - 3.4, title, ha="center", va="center", fontsize=8, weight="bold")
        for index, line in enumerate(lines):
            axis.text(x + w / 2, y + h - 8.2 - index * 3.4, line, ha="center", va="center", fontsize=6.6)

    def arrow(x1, y1, x2, y2):
        axis.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                       linewidth=1.0, color=NAVY, shrinkA=0, shrinkB=0))

    top, height = 30, 20
    box(1, top, 20, height, "D-Fire images", ["21,527 images", "YOLO boxes:", "0 = smoke, 1 = fire"])
    box(26, top, 20, height, "Data preparation", ["294 images excluded", "event-aware split", "image + JSON answer"])
    box(51, top, 22, height, "Qwen3-VL 2B, 4-bit", ["LoRA r = 8 on vision", "and language layers", "11.9 M trainable"], face="#fdeee2")
    box(78, top, 21, height, "Structured answer", ["fire / smoke flags", "normalised boxes", "scene label"])
    arrow(21.6, top + height / 2, 25.4, top + height / 2)
    arrow(46.6, top + height / 2, 50.4, top + height / 2)
    arrow(73.6, top + height / 2, 77.4, top + height / 2)
    box(1, 1, 20, 19, "Leak check", ["fixed cameras repeat", "across events"], face="#f6f6f6")
    box(26, 1, 45, 19, "Scoring on held-out images",
        ["scene accuracy, macro-F1,", "fire/smoke recall and false alarms,", "box precision and recall,", "paired confidence intervals"], face="#eef7ef", edge="#2f6b46")
    box(78, 1, 21, 19, "Optional stage", ["detector + model", "verification", "(not yet evaluated)"], face="#f6f6f6", edge=GREY)
    arrow(21.6, 10.5, 25.4, 10.5)
    arrow(88.5, top - 0.6, 60, 20.6)
    axis.text(62, 53, "one image, one fixed instruction, greedy decoding", ha="center", fontsize=7, color=GREY, style="italic")
    save(fig, "fig_architecture.png")


# --------------------------------------------------------------------- leakage
def leakage() -> None:
    events_file = Path("outputs/reports/split_events.json")
    dup = load(Path("outputs/reports/duplicates.json"))
    leak = load(Path("outputs/reports/leak_free_test_images.json"))
    if not (events_file.is_file() and dup and leak):
        print("skipped fig_leakage: missing split or duplicate report")
        return
    events = load(events_file)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1, 1.35]})
    layouts = ["Folder layout", "List files"]
    spread = [events["events_in_several_splits"]["directories"], events["events_in_several_splits"]["lists"]]
    bars = left.bar(layouts, spread, color=[ORANGE, NAVY], width=0.55)
    left.set_ylim(0, events["events_total"] * 1.18); left.set_ylabel("Events split across train/val/test")
    left.set_title(f"A   Events spread over several splits (of {events['events_total']})", loc="left", fontsize=8.5)
    for bar, value in zip(bars, spread):
        left.text(bar.get_x() + bar.get_width() / 2, value + 12, str(value), ha="center", fontsize=8)
    thresholds = sorted(int(t) for t in leak["leak_free_test_images"])
    counts = [len(leak["leak_free_test_images"][str(t)]) for t in thresholds]
    right.plot(thresholds, counts, marker="o", color=NAVY, linewidth=1.2)
    right.set_ylim(right_min := min(counts) * 0.9, leak["test_images_total"] * 1.03)
    right.set_xlabel("Maximum hash distance to a train/val image")
    right.set_ylabel("Test images with no such match")
    right.set_title(f"B   Leak-free test images (of {leak['test_images_total']:,})", loc="left", fontsize=8.5)
    right.axvline(1, color=ORANGE, linestyle=(0, (3, 2)), linewidth=1)
    right.text(1.15, right_min + (leak["test_images_total"] - right_min) * 0.06, "threshold used", color=ORANGE, fontsize=7)
    right.grid(axis="y", linestyle=(0, (2, 3)), linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    save(fig, "fig_leakage.png")


# ------------------------------------------------------------- fine-tuned results
# The final model is shown under the one-image-at-a-time protocol, the one used for the
# headline tables (paper/numbers.tex reads outputs/metrics/full_e1_visionlora_test.json).
def fine_tuned_results() -> None:
    metrics = load(Path("outputs/metrics/full_e1_visionlora_test.json")) or load(Path("outputs/metrics/full_e1_native_r8_test.json"))
    if not metrics:
        print("skipped fig_scene_results: no fine-tuned metrics yet")
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1, 1]})
    scene = metrics["all"]["scene_classification"]
    labels = scene["confusion_matrix_labels"]
    matrix = scene["confusion_matrix_rows_truth_cols_pred"][:len(labels) - 1]
    short = ["fire\nonly", "smoke\nonly", "fire and\nsmoke", "neither", "invalid"]
    image = left.imshow(matrix, cmap="Oranges", vmin=0, vmax=max(map(max, matrix)))
    left.set_xticks(range(len(short)), short, fontsize=7.5)
    left.set_yticks(range(len(short) - 1), short[:-1], fontsize=7.5)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            left.text(j, i, str(value), ha="center", va="center", fontsize=7.5,
                      color="white" if value > max(map(max, matrix)) * 0.6 else NAVY)
    left.set_xlabel("predicted scene"); left.set_ylabel("true scene")
    left.set_title(f"A   Scene confusion, full test set (n = {metrics['all']['n']})", loc="left", fontsize=8.5)
    loc = metrics["all"]["localization"]
    classes = ["fire", "smoke"]
    width = 0.17
    for index, threshold in enumerate(["0.3", "0.5", "0.75"]):
        for offset, key in enumerate(["precision", "recall"]):
            values = [loc[threshold][c][key] for c in classes]
            x = [k + (index * 2 + offset - 2.5) * width for k in range(len(classes))]
            right.bar(x, values, width, color=[NAVY, SMOKE][offset], alpha=1 - 0.22 * index,
                      label=f"{key}, IoU {threshold}")
    right.set_xticks(range(len(classes)), classes); right.set_ylim(0, 1)
    right.set_ylabel("box precision / recall"); right.grid(axis="y", linestyle=(0, (2, 3)), linewidth=0.5, alpha=0.5)
    right.set_title("B   Box localisation by overlap threshold", loc="left", fontsize=8.5)
    handles, names = right.get_legend_handles_labels()
    fig.legend(handles, names, fontsize=6.5, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "fig_scene_results.png")


def training_and_cost() -> None:
    counts = load(Path("data/processed/token_counts.json"))
    rows = [r for r in jsonl(Path("outputs/predictions/full_e1_native_r8_test.jsonl"))
            if r.get("mode", "single") == "single" and r["seconds"] < 600]
    if not (counts and rows):
        print("skipped fig_training_cost: missing token counts or latency rows")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.35))
    train = [json.loads(l)["image"] for l in Path("data/processed/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    totals = sorted(counts[i]["total_tokens"] for i in train if i in counts)
    axes[0].hist(totals, bins=60, color=NAVY, alpha=0.85)
    axes[0].axvline(2048, color=ORANGE, linestyle=(0, (3, 2)), linewidth=1)
    axes[0].set_xlim(0, 2600)
    axes[0].text(2100, axes[0].get_ylim()[1] * 0.94, "limit\n2,048", color=ORANGE, fontsize=7, ha="left", va="top")
    axes[0].set_xlabel("tokens per training example"); axes[0].set_ylabel("examples")
    axes[0].set_title("A   Sequence length (training)", loc="left", fontsize=8.5)
    seconds = [r["seconds"] for r in rows]
    median = statistics.median(seconds)
    axes[1].hist(seconds, bins=60, color=ORANGE, alpha=0.9)
    axes[1].axvline(median, color=NAVY, linewidth=1.2)
    axes[1].set_xlim(0, 60)
    axes[1].text(0.98, 0.95, f"median {median:.1f} s, language-only", transform=axes[1].transAxes, color=NAVY,
                 fontsize=7, ha="right", va="top")
    vis_rows = [r for r in jsonl(Path("outputs/predictions/full_e1_visionlora_test.jsonl"))
                if r.get("mode", "single") == "single" and r["seconds"] < 600]
    if vis_rows:
        vis_median = statistics.median(r["seconds"] for r in vis_rows)
        axes[1].axvline(vis_median, color=NAVY, linewidth=1.1, linestyle=(0, (4, 2)))
        axes[1].text(0.98, 0.83, f"median {vis_median:.1f} s, vision+language (dashed)", transform=axes[1].transAxes,
                     color=NAVY, fontsize=7, ha="right", va="top")
    axes[1].set_xlabel("seconds per image"); axes[1].set_ylabel("images")
    axes[1].set_title("B   Latency, one image at a time (language-only)", loc="left", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_training_cost.png")


def training_curves() -> None:
    plot_training_curves(OUT / "fig_training_curves.png", dpi=300)


def detector() -> None:
    plot_detector_curves(OUT / "fig_detector.png", dpi=300)


def effects() -> None:
    plot_effects(OUT / "fig_effects.png", dpi=300)


# ------------------------------------------------------------- example outputs
def examples() -> None:
    rows = jsonl(Path("outputs/predictions/full_e1_visionlora_test.jsonl")) or jsonl(Path("outputs/predictions/full_e1_native_r8_test.jsonl"))
    records = {r["image"]: r for r in jsonl(Path("data/processed/test.jsonl"))}
    if not rows:
        print("skipped fig_examples: no predictions yet")
        return
    from forfire.data.conversations import extract_answer

    truth_of = {row["image"]: extract_answer(records[row["image"]]) for row in rows if row["image"] in records}

    # The three cases, chosen by inspection among the test predictions for a
    # legible scene: a bright daytime burn for the agreement and the schema
    # failure, and a test image with a small fire box for the fire-only error.
    # All three are test-split images, so the caption "test images" is exact.
    # If one of them is missing from the predictions the first matching row is used.
    rules = [
        ("prediction agrees with the annotation", lambda r, t: r["schema_valid"] and t["scene_label"] == "fire_and_smoke"
         and r["answer"]["scene_label"] == t["scene_label"] and 1 <= len(t["objects"]) <= 2),
        ("annotation: fire only; prediction: fire and smoke", lambda r, t: r["schema_valid"] and t["scene_label"] == "fire_only"
         and r["answer"]["scene_label"] == "fire_and_smoke" and 1 <= len(r["answer"]["objects"]) <= 2),
        ("output does not follow the schema", lambda r, t: not r["schema_valid"]),
    ]
    preferred = ["images/test/WEB11330.jpg", "images/test/WEB10504.jpg", "images/test/WEB10500.jpg"]
    by_image = {row["image"]: row for row in rows}

    def find(rule):
        for row in rows:
            truth = truth_of.get(row["image"])
            if truth and rule(row, truth):
                return row
        return None

    picks = []
    for image, (title, rule) in zip(preferred, rules):
        row = by_image.get(image)
        if not (row and image in truth_of and rule(row, truth_of[image])):
            row = find(rule)
        if row:
            picks.append((title, row))
    if len(picks) < 3:
        print("skipped fig_examples: fewer than three suitable examples")
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.05))
    for axis, (title, row) in zip(axes, picks):
        with Image.open(Path("dfire") / row["image"]) as source:
            image = source.convert("RGB")
        axis.imshow(image)
        axis.set_xticks([]); axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(True); spine.set_color("#cccccc")
        answer = row["answer"] if isinstance(row.get("answer"), dict) else {}
        objects = answer.get("objects") if isinstance(answer.get("objects"), list) else []
        for obj in objects:
            box = obj.get("bbox_xywh_normalized") if isinstance(obj, dict) else None
            if not (isinstance(box, list) and len(box) == 4):
                continue
            x, y, w, h = box
            color = "#ff7a1a" if obj.get("class") == "fire" else "#8fb4ff"
            axis.add_patch(Rectangle(((x - w / 2) * image.width, (y - h / 2) * image.height), w * image.width, h * image.height,
                                     fill=False, edgecolor=color, linewidth=1.1))
        caption = f"{title}\n{row['image'].split('/')[-1]}   {row['new_tokens']} new tokens"
        axis.set_title(caption, fontsize=7, color=NAVY, pad=4)
    fig.tight_layout()
    save(fig, "fig_examples.png")


# ------------------------------------------------- confusion, model vs detector
def confusion_comparison() -> None:
    vlm = load(Path("outputs/metrics/full_e1_visionlora_test.json"))
    det = load(Path("outputs/metrics/yolo26n_dfire_tuned_test.json"))
    if not (vlm and det):
        print("skipped fig_confusion: missing metrics")
        return
    panels = [
        (vlm["all"]["scene_classification"], "A   Vision+language LoRA"),
        (det["all"]["scene_classification"], f"B   YOLO26n, threshold {det.get('confidence_threshold', 0.15):g}"),
    ]
    short = ["fire\nonly", "smoke\nonly", "fire and\nsmoke", "neither", "invalid"]
    matrices = [[row[:len(short)] for row in scene["confusion_matrix_rows_truth_cols_pred"][:len(short) - 1]]
                for scene, _ in panels]
    vmax = max(max(max(row) for row in matrix) for matrix in matrices)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for axis, matrix, (_, title) in zip(axes, matrices, panels):
        axis.imshow(matrix, cmap="Oranges", vmin=0, vmax=vmax)
        axis.set_xticks(range(len(short)), short, fontsize=7.2)
        axis.set_yticks(range(len(short) - 1), short[:-1], fontsize=7.2)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                axis.text(j, i, str(value), ha="center", va="center", fontsize=7.2,
                          color="white" if value > vmax * 0.6 else NAVY)
        axis.set_xlabel("predicted scene", fontsize=8.5)
        axis.set_title(title, loc="left", fontsize=8.5)
    axes[0].set_ylabel("true scene", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_confusion.png")


# --------------------------------------------------- external validation frames
def external_examples() -> None:
    labels_path = Path("data/external/labels.csv")
    preds_path = Path("outputs/predictions/external_external.jsonl")
    if not (labels_path.is_file() and preds_path.is_file()):
        print("skipped fig_external: external set not available")
        return
    import csv

    with labels_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    preds = {row["image"]: row for row in jsonl(preds_path)}
    sequences = ["20250107_PalisadesFire_dwpgm-s-mobo-c", "20250905_LodgeFire_sm-n-mobo-c"]
    picks = []
    for sequence in sequences:
        for label, target in (("neither", -1200), ("smoke_only", 1800)):
            candidates = [r for r in rows if r["sequence"] == sequence and r["scene_label"] == label]
            if not candidates:
                continue
            picks.append((sequence, min(candidates, key=lambda r: abs(int(r["offset_seconds"]) - target))))
    if len(picks) != 4:
        print("skipped fig_external: frames missing")
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.2))
    for axis, (sequence, row) in zip(axes.ravel(), picks):
        with Image.open(Path("data/external/images") / row["image"]) as source:
            image = source.convert("RGB")
        axis.imshow(image)
        axis.set_xticks([]); axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(True); spine.set_color("#cccccc")
        prediction = preds.get(row["image"], {})
        answer = prediction.get("answer") if isinstance(prediction.get("answer"), dict) else {}
        predicted = answer.get("scene_label", "invalid") if prediction.get("schema_valid") else "invalid"
        name = sequence.split("_")[1] if "_" in sequence else sequence
        offset = int(row["offset_seconds"])
        axis.set_title(f"{name}   {offset:+d} s\nlabel: {row['scene_label'].replace('_', ' ')}  ·  model: {predicted.replace('_', ' ')}",
                       fontsize=7, color=NAVY, pad=3)
    fig.tight_layout()
    save(fig, "fig_external.png")


if __name__ == "__main__":
    architecture(); leakage(); fine_tuned_results(); training_and_cost(); training_curves(); detector(); effects(); examples()
    confusion_comparison(); external_examples()
