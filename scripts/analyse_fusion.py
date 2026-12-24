"""Exploratory fusion of the adapted VLM and the tuned YOLO26n detector.

Both models were trained separately; here their saved test predictions are
combined per image with fixed, parameter-free rules (no fitting on the test
set). For every rule the script reports scene accuracy, macro-F1 and an exact
McNemar test against the adapted model. Exploratory only: a rule chosen by
looking at the test set is optimistic, so a confirmatory estimate needs
validation-split predictions for both models.

    python scripts/analyse_fusion.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forfire.data.conversations import extract_answer  # noqa: E402
from forfire.evaluation.classification_metrics import classification_metrics  # noqa: E402

SCENE = {
    (True, False): "fire_only",
    (False, True): "smoke_only",
    (True, True): "fire_and_smoke",
    (False, False): "neither",
}


def load(path: str) -> dict[str, dict]:
    rows = [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["image"]: row for row in rows}


def flags(row: dict) -> tuple[bool, bool] | None:
    answer = row.get("answer") if isinstance(row.get("answer"), dict) else None
    if not row.get("schema_valid") or answer is None:
        return None
    return bool(answer.get("fire_detected")), bool(answer.get("smoke_detected"))


def combine(vlm: tuple[bool, bool] | None, yolo: tuple[bool, bool], rule: str) -> tuple[bool, bool]:
    if vlm is None:
        return yolo
    fire, smoke = vlm
    y_fire, y_smoke = yolo
    if rule == "vlm":
        return vlm
    if rule == "yolo":
        return yolo
    if rule == "or":
        return fire or y_fire, smoke or y_smoke
    if rule == "and":
        return fire and y_fire, smoke and y_smoke
    if rule == "smoke_or":
        return fire, smoke or y_smoke
    if rule == "fire_or":
        return fire or y_fire, smoke
    if rule == "smoke_and":
        return fire, smoke and y_smoke
    if rule == "drop_smoke":
        # trust the detector when it sees no smoke at all
        return (fire, False) if (smoke and not y_smoke and not y_fire) else (fire, smoke)
    raise ValueError(rule)


RULES = ["vlm", "yolo", "or", "and", "smoke_or", "fire_or", "smoke_and", "drop_smoke"]


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Exact two-sided McNemar on correctness lists."""
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    # two-sided exact binomial p
    from math import comb

    tail = sum(comb(n, k) for k in range(0, min(n01, n10) + 1)) / 2 ** n
    return n01, n10, min(1.0, 2 * tail)


def main() -> int:
    truth = {}
    for line in (ROOT / "data/processed/test.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            truth[record["image"]] = extract_answer(record)["scene_label"]
    vlm = load("outputs/predictions/full_e1_visionlora_test.jsonl")
    yolo = load("outputs/predictions/yolo26n_dfire_tuned_test.jsonl")
    images = [image for image in truth if image in vlm and image in yolo]
    print(f"images with both predictions: {len(images)}")

    y_true = [truth[i] for i in images]
    vlm_flags = [flags(vlm[i]) for i in images]
    yolo_flags = [flags(yolo[i]) for i in images]
    vlm_scene = [SCENE[f] if f else "invalid" for f in vlm_flags]
    vlm_ok = [p == t for p, t in zip(vlm_scene, y_true)]
    yolo_scene = [SCENE[f] for f in yolo_flags]
    print(f"at least one model right: {sum(1 for t, a, b in zip(y_true, vlm_scene, yolo_scene) if t in (a, b)) / len(images):.4f}")

    results = []
    for rule in RULES:
        predicted = []
        for i in range(len(images)):
            if rule == "vlm":
                scene = vlm_scene[i]
            elif rule == "yolo":
                scene = yolo_scene[i]
            else:
                scene = SCENE[combine(vlm_flags[i], yolo_flags[i], rule)]
            predicted.append(scene)
        metrics = classification_metrics(y_true, predicted)
        ok = [p == t for p, t in zip(predicted, y_true)]
        n01, n10, p = mcnemar(ok, vlm_ok)
        results.append((rule, metrics["accuracy"], metrics["macro_f1"], n01, n10, p, metrics))

    results.sort(key=lambda row: -row[1])
    print(f"\n{'rule':<12}{'acc':>8}{'macroF1':>9}{'vs VLM (fix/break)':>22}{'p':>10}")
    for rule, acc, mf, n01, n10, p, _ in results:
        print(f"{rule:<12}{acc:>8.4f}{mf:>9.4f}{f'{n01} / {n10}':>22}{p:>10.3g}")

    best = results[0]
    rule, acc, mf, n01, n10, p, metrics = best
    matrix = metrics["confusion_matrix_rows_truth_cols_pred"]
    labels = metrics["confusion_matrix_labels"]
    print(f"\nbest rule '{rule}': accuracy {acc:.4f}, macro-F1 {mf:.4f}, McNemar vs VLM p={p:.3g} (fixes {n01}, breaks {n10})")
    print("confusion (rows truth, cols pred):", labels)
    for label, row in zip(labels[:-1], matrix):
        print(f"  {label:<15}{row}")
    # bootstrap interval for the best rule and a leak-free sanity check
    rng = random.Random(3407)
    truth_of = {i: t for i, t in zip(images, y_true)}
    def rule_predictions(rule_name):
        out = []
        for i in range(len(images)):
            if rule_name == "vlm":
                out.append(vlm_scene[i])
            elif rule_name == "yolo":
                out.append(yolo_scene[i])
            else:
                out.append(SCENE[combine(vlm_flags[i], yolo_flags[i], rule_name)])
        return out
    best_pred = rule_predictions(rule)
    vlm_pred = rule_predictions("vlm")
    yolo_pred = rule_predictions("yolo")
    boots = []
    for _ in range(1000):
        idx = [rng.randrange(len(images)) for _ in range(len(images))]
        boots.append(sum(best_pred[k] == y_true[k] for k in idx) / len(idx))
    boots.sort()
    ci = (boots[25], boots[975])
    print(f"bootstrap 95% interval for '{rule}': [{ci[0]:.4f}, {ci[1]:.4f}]")

    leak = json.loads((ROOT / "outputs/reports/leak_free_test_images.json").read_text(encoding="utf-8"))
    keep = set(leak["leak_free_test_images"]["1"])
    lf = [k for k, image in enumerate(images) if image in keep]
    print(f"leak-free subset n={len(lf)}")
    for name, pred in (("vlm", vlm_pred), ("yolo", yolo_pred), (rule, best_pred)):
        acc = sum(pred[k] == y_true[k] for k in lf) / len(lf)
        print(f"  {name:<12}{acc:.4f}")

    out = {
        "images": len(images),
        "best_rule": rule,
        "best_accuracy": acc,
        "best_accuracy_ci95": list(ci),
        "leak_free": {name: sum(pred[k] == y_true[k] for k in lf) / len(lf)
                      for name, pred in (("vlm", vlm_pred), ("yolo", yolo_pred), (rule, best_pred))},
        "rules": [{"rule": r, "accuracy": a, "macro_f1": m, "fixes": f, "breaks": b, "mcnemar_p": pv,
                   "confusion": {"labels": labels, "rows": metrics["confusion_matrix_rows_truth_cols_pred"]}}
                  for r, a, m, f, b, pv, metrics in results],
    }
    (ROOT / "outputs/reports/fusion_vlm_yolo_test.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote outputs/reports/fusion_vlm_yolo_test.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
