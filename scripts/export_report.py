"""Paired comparison of two evaluated models on identical test records.

    python scripts/export_report.py --a full_e1_native_r8 --b base --split test

Both models must have predictions for the same split. The comparison is
paired (per image) and reports effect sizes with 95% bootstrap confidence
intervals and an exact McNemar test, on the full set and the leak-free subset.
Nothing in the report is interpreted: numbers, intervals and p-values only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forfire.data.conversations import extract_answer  # noqa: E402
from forfire.evaluation.classification_metrics import (  # noqa: E402
    classification_metrics,
    flag_counts,
    per_class_metrics,
)

SPLIT_FILES = {"train": "train.jsonl", "validation": "validation.jsonl", "test": "test.jsonl"}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value.

    ``b``: images correct for A only; ``c``: correct for B only.
    """
    n = b + c
    if n == 0:
        return 1.0

    def choose(n_value: int, k: int) -> int:
        return math.comb(n_value, k)

    tail = sum(choose(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] if low == high else ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def paired_bootstrap(
    truth: list[str], pred_a: list[str], pred_b: list[str], resamples: int, seed: int
) -> dict:
    """Bootstrap the per-image difference A minus B (resampling images, both models together)."""
    rng = random.Random(seed)
    size = len(truth)
    keys = {
        "accuracy": lambda y, p: classification_metrics(y, p)["accuracy"],
        "macro_f1": lambda y, p: classification_metrics(y, p)["macro_f1"],
        "fire_only_recall": lambda y, p: classification_metrics(y, p)["per_class"]["fire_only"]["recall"],
        "smoke_only_recall": lambda y, p: classification_metrics(y, p)["per_class"]["smoke_only"]["recall"],
        "fire_and_smoke_recall": lambda y, p: classification_metrics(y, p)["per_class"]["fire_and_smoke"]["recall"],
    }
    point = {name: fn(truth, pred_a) - fn(truth, pred_b) for name, fn in keys.items()}
    samples: dict[str, list[float]] = {name: [] for name in keys}
    for _ in range(resamples):
        indices = [rng.randrange(size) for _ in range(size)]
        y = [truth[i] for i in indices]
        a = [pred_a[i] for i in indices]
        b = [pred_b[i] for i in indices]
        for name, fn in keys.items():
            samples[name].append(fn(y, a) - fn(y, b))
    result = {}
    for name in keys:
        low, high = _percentile(samples[name], 0.025), _percentile(samples[name], 0.975)
        result[name] = {
            "difference_a_minus_b": point[name], "ci95_low": low, "ci95_high": high,
            "ci_excludes_zero": None if low is None else (low > 0 or high < 0),
        }
    return result | {"resamples": resamples, "seed": seed, "n": size}


def load(name: str, split: str, records: list[dict]) -> tuple[list[dict], dict]:
    rows = [json.loads(l) for l in (Path("outputs/predictions") / f"{name}_{split}.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    metrics = json.loads((Path("outputs/metrics") / f"{name}_{split}.json").read_text(encoding="utf-8"))
    by_image = {r["image"]: r for r in rows}
    return [by_image[r["image"]] for r in records if r["image"] in by_image], metrics


def scene_predictions(rows: list[dict]) -> list[str]:
    return ["invalid" if not r["schema_valid"] else r["answer"]["scene_label"] for r in rows]


def flat_flag_rows(name: str, metrics: dict, subsets: tuple[str, ...] = ("all", "leak_free")) -> list[dict]:
    out = []
    for subset in subsets:
        if subset not in metrics:
            continue
        m = metrics[subset]
        scene = m["scene_classification"]
        row = {"model": name, "subset": subset, "n": m["n"], "accuracy": scene["accuracy"],
               "macro_f1": scene["macro_f1"], "invalid_outputs": scene["invalid_predictions"]}
        for label, values in scene["per_class"].items():
            for key in ("precision", "recall", "f1"):
                row[f"{label}_{key}"] = values[key]
        for flag in ("fire", "smoke"):
            for key in ("recall", "precision", "false_positive_rate", "f1"):
                row[f"{flag}_{key}"] = m[f"{flag}_flag"][key]
        out.append(row)
    return out


def localization_rows(name: str, metrics: dict) -> list[dict]:
    out = []
    for subset in ("all", "leak_free"):
        if subset not in metrics:
            continue
        for threshold, entry in metrics[subset]["localization"].items():
            for cls in ("fire", "smoke", "all"):
                if cls in entry:
                    out.append({"model": name, "subset": subset, "iou": threshold, "class": cls, **{
                        k: entry[cls][k] for k in ("precision", "recall", "f1", "tp", "fp", "fn", "mean_iou_of_matched")}})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired comparison of two evaluated models.")
    parser.add_argument("--a", required=True, help="First prediction set name (typically the fine-tuned model)")
    parser.add_argument("--b", required=True, help="Second prediction set name (typically 'base')")
    parser.add_argument("--split", default="test")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args(argv)

    records = [json.loads(l) for l in (Path("data/processed") / SPLIT_FILES[args.split]).read_text(
        encoding="utf-8").splitlines() if l.strip()]
    rows_a, metrics_a = load(args.a, args.split, records)
    rows_b, metrics_b = load(args.b, args.split, records)
    # Compare only on the records both models were run on.
    images_a = {r["image"] for r in rows_a}
    images_b = {r["image"] for r in rows_b}
    both = images_a & images_b
    records = [r for r in records if r["image"] in both]
    rows_a, _ = load(args.a, args.split, records)
    rows_b, _ = load(args.b, args.split, records)
    if len(records) < len(images_a) or len(records) < len(images_b):
        print(f"NOTE: comparing on the {len(records)} records both models were run on", file=sys.stderr)

    truth = [extract_answer(r)["scene_label"] for r in records]
    pred_a, pred_b = scene_predictions(rows_a), scene_predictions(rows_b)
    report: dict = {"a": args.a, "b": args.b, "split": args.split, "n": len(records)}

    leak = Path("outputs/reports/leak_free_test_images.json")
    leak_free = set(json.loads(leak.read_text(encoding="utf-8"))["leak_free_test_images"]["1"]) if leak.is_file() else set()

    def subset_report(indices: list[int]) -> dict:
        y = [truth[i] for i in indices]
        a = [pred_a[i] for i in indices]
        b = [pred_b[i] for i in indices]
        correct_a = [p == t for p, t in zip(a, y)]
        correct_b = [p == t for p, t in zip(b, y)]
        only_a = sum(1 for x, z in zip(correct_a, correct_b) if x and not z)
        only_b = sum(1 for x, z in zip(correct_a, correct_b) if z and not x)
        return {
            "n": len(indices),
            "accuracy_a": sum(correct_a) / len(indices),
            "accuracy_b": sum(correct_b) / len(indices),
            "correct_a_only": only_a, "correct_b_only": only_b,
            "mcnemar_exact_p": mcnemar_exact(only_a, only_b),
            "paired_bootstrap": paired_bootstrap(y, a, b, args.resamples, args.seed),
        }

    all_indices = list(range(len(records)))
    report["all"] = subset_report(all_indices)
    clean_indices = [i for i, r in enumerate(records) if r["image"] in leak_free]
    report["leak_free"] = subset_report(clean_indices) if clean_indices else None
    report["per_model"] = {args.a: flat_flag_rows(args.a, metrics_a), args.b: flat_flag_rows(args.b, metrics_b)}
    report["localization"] = {"a": localization_rows(args.a, metrics_a), "b": localization_rows(args.b, metrics_b)}
    tables = Path("outputs/tables"); tables.mkdir(parents=True, exist_ok=True)
    rows = flat_flag_rows(args.a, metrics_a) + flat_flag_rows(args.b, metrics_b)
    write_csv(tables / "scene_and_flag_metrics.csv", rows)
    write_csv(tables / "localization_metrics.csv",
              localization_rows(args.a, metrics_a) + localization_rows(args.b, metrics_b))
    write_csv(tables / "paired_comparison.csv", [
        {"subset": s, "metric": m, **{k: v for k, v in values.items() if k not in ("resamples", "seed", "n")}}
        for s in ("all", "leak_free") if report.get(s)
        for m, values in report[s]["paired_bootstrap"].items() if isinstance(values, dict)
    ])
    for name, metrics in ((args.a, metrics_a), (args.b, metrics_b)):
        for subset in ("all", "leak_free"):
            if subset in metrics:
                write_csv(tables / f"confusion_{name}_{subset}.csv",
                          confusion_rows(metrics[subset]["scene_classification"]))
    output = Path("outputs/reports") / f"comparison_{args.a}_vs_{args.b}_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Paired comparison on {len(records)} {args.split} images: A = {args.a}, B = {args.b}")
    for subset in ("all", "leak_free"):
        block = report.get(subset)
        if not block:
            continue
        print(f"\n[{subset}] n={block['n']}  accuracy A {block['accuracy_a']:.4f}  B {block['accuracy_b']:.4f}")
        print(f"  correct for A only {block['correct_a_only']}, for B only {block['correct_b_only']}, "
              f"McNemar exact p = {block['mcnemar_exact_p']:.3g}")
        for metric, values in block["paired_bootstrap"].items():
            if isinstance(values, dict):
                mark = "" if values["ci_excludes_zero"] is None else ("" if not values["ci_excludes_zero"] else "  *")
                print(f"  {metric:<22} A-B {values['difference_a_minus_b']:+.4f}  "
                      f"95% CI [{values['ci95_low']:+.4f}, {values['ci95_high']:+.4f}]{mark}")
    print("\n* = the 95% confidence interval of the paired difference excludes zero.")
    print(f"Report saved to {output}; tables in {tables}")
    return 0


def confusion_rows(scene: dict) -> list[dict]:
    labels = scene["confusion_matrix_labels"]
    return [{"truth": label, **{f"pred_{p}": count for p, count in zip(labels, row)}}
            for label, row in zip(labels, scene["confusion_matrix_rows_truth_cols_pred"])]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
