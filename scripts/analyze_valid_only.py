"""Fix A: separate format compliance from scene understanding.

    python scripts/analyze_valid_only.py

The base model often fails to produce a JSON object at all. Counting those
failures as wrong scene labels mixes "cannot follow the output format" with
"cannot read the scene". This script reports, for every saved prediction set:

* schema-valid rate (share of outputs that parse and satisfy the schema);
* accuracy over all images (invalid counts as wrong);
* accuracy and macro-F1 restricted to images whose output IS schema-valid;
* a paired valid-only comparison against the base model on the images where
  both models produced a valid output.

Writes outputs/reports/valid_only_comparison.json. No GPU, no network.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_report import mcnemar_exact, paired_bootstrap  # noqa: E402
from forfire.data.conversations import extract_answer  # noqa: E402
from forfire.evaluation.classification_metrics import classification_metrics  # noqa: E402

OUT = Path("outputs/reports/valid_only_comparison.json")
PREDICTIONS = Path("outputs/predictions")


def main() -> int:
    records = [json.loads(l) for l in Path("data/processed/test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    truth = {r["image"]: extract_answer(r)["scene_label"] for r in records}

    models: dict[str, dict] = {}
    per_image: dict[str, dict[str, tuple[bool, str]]] = {}
    for path in sorted(PREDICTIONS.glob("*_test.jsonl")):
        name = path.name.removesuffix("_test.jsonl")
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if r.get("image") in truth]
        if not rows:
            continue
        n = len(rows)
        valid = [r for r in rows if r.get("schema_valid")]
        y_valid = [truth[r["image"]] for r in valid]
        p_valid = [r["answer"]["scene_label"] for r in valid]
        all_correct = sum(1 for r in rows if r.get("schema_valid") and r["answer"]["scene_label"] == truth[r["image"]])
        valid_correct = sum(1 for r in valid if r["answer"]["scene_label"] == truth[r["image"]])
        macro = None
        if valid:
            try:
                macro = classification_metrics(y_valid, p_valid)["macro_f1"]
            except Exception:
                macro = None
        models[name] = {
            "n": n,
            "schema_valid": len(valid),
            "schema_valid_rate": len(valid) / n,
            "invalid": n - len(valid),
            "accuracy_all": all_correct / n,
            "accuracy_among_valid": valid_correct / len(valid) if valid else None,
            "macro_f1_among_valid": macro,
        }
        per_image[name] = {r["image"]: (bool(r.get("schema_valid")), r["answer"]["scene_label"] if r.get("schema_valid") else "invalid")
                           for r in rows}

    pairs: dict[str, dict] = {}
    if "base" in per_image:
        for name, table in per_image.items():
            if name == "base":
                continue
            common = sorted(set(table) & set(per_image["base"]))
            both_valid = [img for img in common if table[img][0] and per_image["base"][img][0]]
            if len(both_valid) < 10:
                continue
            y = [truth[i] for i in both_valid]
            a = [table[i][1] for i in both_valid]
            b = [per_image["base"][i][1] for i in both_valid]
            correct_a = [pa == t for pa, t in zip(a, y)]
            correct_b = [pb == t for pb, t in zip(b, y)]
            only_a = sum(1 for x, z in zip(correct_a, correct_b) if x and not z)
            only_b = sum(1 for x, z in zip(correct_a, correct_b) if z and not x)
            pb = paired_bootstrap(y, a, b, 1000, 3407)
            pairs[f"{name}_vs_base"] = {
                "n_both_valid": len(both_valid),
                "n_common": len(common),
                "accuracy_a": sum(correct_a) / len(both_valid),
                "accuracy_b": sum(correct_b) / len(both_valid),
                "accuracy_difference": pb["accuracy"]["difference_a_minus_b"],
                "ci95_low": pb["accuracy"]["ci95_low"],
                "ci95_high": pb["accuracy"]["ci95_high"],
                "ci_excludes_zero": pb["accuracy"]["ci_excludes_zero"],
                "mcnemar_exact_p": mcnemar_exact(only_a, only_b),
                "correct_a_only": only_a,
                "correct_b_only": only_b,
            }

    result = {"note": "accuracy_among_valid restricts to images where the model produced a schema-valid output; "
                      "pairs compare two models on images where BOTH outputs were schema-valid",
              "models": models, "pairs": pairs}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"{'model':<34}{'n':>6}{'valid%':>8}{'acc_all':>9}{'acc_valid':>10}{'macroF_valid':>13}")
    for name, m in models.items():
        macro = f"{m['macro_f1_among_valid']:.3f}" if m["macro_f1_among_valid"] is not None else "n/a"
        av = f"{m['accuracy_among_valid']:.3f}" if m["accuracy_among_valid"] is not None else "n/a"
        print(f"{name:<34}{m['n']:>6}{100 * m['schema_valid_rate']:>7.1f}%{m['accuracy_all']:>9.3f}{av:>10}{macro:>13}")
    print()
    for key, p in pairs.items():
        print(f"{key}: both valid n={p['n_both_valid']}  A={p['accuracy_a']:.3f} B={p['accuracy_b']:.3f} "
              f"diff={p['accuracy_difference']:+.3f} [{p['ci95_low']:+.3f}, {p['ci95_high']:+.3f}] p={p['mcnemar_exact_p']:.3g}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
