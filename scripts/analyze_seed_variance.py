"""Fix B: how much do the vision+language LoRA results vary between seeds?

    python scripts/analyze_seed_variance.py

Reads the test metrics of every full_e1_visionlora* run present under
outputs/metrics (seed 3407, then the repeat seeds 1234 and 2025) and reports
accuracy, macro-F1 and leak-free accuracy per seed, their mean and spread, and
the paired comparisons against the first seed when those files exist.

Writes outputs/reports/visionlora_seed_variance.json. No GPU, no network.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

OUT = Path("outputs/reports/visionlora_seed_variance.json")
RUNS = [
    ("full_e1_visionlora_b8", "full_e1_visionlora", 3407),
    ("full_e1_visionlora_seed2_b8", "full_e1_visionlora_seed2", 1234),
    ("full_e1_visionlora_seed3_b8", "full_e1_visionlora_seed3", 2025),
]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main() -> int:
    seeds: list[dict] = []
    for metric_name, adapter_name, seed in RUNS:
        data = load(Path("outputs/metrics") / f"{metric_name}_test.json")
        if not data or "all" not in data:
            continue
        block = data["all"]
        scene = block["scene_classification"]
        sci = block.get("scene_confidence_intervals_95", {})
        lf = data.get("leak_free", {})
        lf_scene = lf.get("scene_classification", {})
        seeds.append({
            "seed": seed,
            "adapter": adapter_name,
            "metric_name": metric_name,
            "accuracy": scene["accuracy"],
            "accuracy_ci": [sci.get("accuracy", {}).get("low"), sci.get("accuracy", {}).get("high")],
            "macro_f1": scene["macro_f1"],
            "macro_f1_ci": [sci.get("macro_f1", {}).get("low"), sci.get("macro_f1", {}).get("high")],
            "fire_only_recall": scene["per_class"]["fire_only"]["recall"],
            "schema_valid_rate": block.get("structured_output", {}).get("schema_valid_rate"),
            "leak_free_accuracy": lf_scene.get("accuracy"),
            "leak_free_macro_f1": lf_scene.get("macro_f1"),
        })
    if not seeds:
        print("ERROR: no vision+language metrics found", flush=True)
        return 2

    accs = [s["accuracy"] for s in seeds]
    macros = [s["macro_f1"] for s in seeds]
    lf_accs = [s["leak_free_accuracy"] for s in seeds if s["leak_free_accuracy"] is not None]
    summary = {
        "n_seeds": len(seeds),
        "accuracy_mean": statistics.mean(accs),
        "accuracy_sd": statistics.stdev(accs) if len(accs) > 1 else 0.0,
        "accuracy_min": min(accs),
        "accuracy_max": max(accs),
        "macro_f1_mean": statistics.mean(macros),
        "macro_f1_sd": statistics.stdev(macros) if len(macros) > 1 else 0.0,
        "leak_free_accuracy_mean": statistics.mean(lf_accs) if lf_accs else None,
        "leak_free_accuracy_sd": statistics.stdev(lf_accs) if len(lf_accs) > 1 else (0.0 if lf_accs else None),
    }
    comparisons: dict[str, dict] = {}
    reference = "full_e1_visionlora_b8"
    for metric_name, _, _ in RUNS:
        if metric_name == reference:
            continue
        path = Path("outputs/reports") / f"comparison_{metric_name}_vs_{reference}_test.json"
        data = load(path)
        if not data:
            continue
        entry = {}
        for subset in ("all", "leak_free"):
            block = data.get(subset)
            if not block:
                continue
            pb = block["paired_bootstrap"]
            entry[subset] = {
                "n": block["n"],
                "accuracy_a": block["accuracy_a"],
                "accuracy_b": block["accuracy_b"],
                "accuracy_difference": pb["accuracy"]["difference_a_minus_b"],
                "ci95_low": pb["accuracy"]["ci95_low"],
                "ci95_high": pb["accuracy"]["ci95_high"],
                "ci_excludes_zero": pb["accuracy"]["ci_excludes_zero"],
                "macro_f1_difference": pb["macro_f1"]["difference_a_minus_b"],
                "mcnemar_exact_p": block["mcnemar_exact_p"],
                "correct_a_only": block["correct_a_only"],
                "correct_b_only": block["correct_b_only"],
            }
        comparisons[metric_name] = entry

    result = {"reference": reference, "seeds": seeds, "summary": summary, "comparisons_vs_reference": comparisons,
              "note": "repeat seeds vary only the random seed; all other settings are those of full_e1_visionlora"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{'seed':>6} {'accuracy':>9} {'macro-F1':>9} {'leak-free acc':>14} {'schema valid':>13}")
    for s in seeds:
        lf = f"{s['leak_free_accuracy']:.3f}" if s["leak_free_accuracy"] is not None else "n/a"
        sv = f"{100 * s['schema_valid_rate']:.1f}%" if s["schema_valid_rate"] is not None else "n/a"
        print(f"{s['seed']:>6} {s['accuracy']:>9.4f} {s['macro_f1']:>9.4f} {lf:>14} {sv:>13}")
    print(f"mean accuracy {summary['accuracy_mean']:.4f} (sd {summary['accuracy_sd']:.4f}), "
          f"range {summary['accuracy_min']:.4f}-{summary['accuracy_max']:.4f}")
    for name, entry in comparisons.items():
        if "all" in entry:
            e = entry["all"]
            print(f"{name} vs reference: diff {e['accuracy_difference']:+.4f} "
                  f"[{e['ci95_low']:+.4f}, {e['ci95_high']:+.4f}] p={e['mcnemar_exact_p']:.3g}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
