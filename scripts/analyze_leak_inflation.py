"""Does a leaky training split inflate test scores?  Paired analysis.

    python scripts/analyze_leak_inflation.py --clean-model <name> --leaky-model <name>

Two models are evaluated on the SAME test records (the event-aware test split):

* ``clean``  was trained on the event-aware training split;
* ``leaky``  was trained on the folder layout, whose training and validation
            images overlap this test set for many images.

Each test image is placed in a group by whether the leaky model saw it (or a
folder-split sibling) during training. The difference between the models is
computed per group with a paired bootstrap and an exact McNemar test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_report import load, mcnemar_exact, paired_bootstrap, scene_predictions  # noqa: E402
from forfire.data.conversations import extract_answer  # noqa: E402
from forfire.evaluation.classification_metrics import classification_metrics  # noqa: E402


def seen_images(folder_split_dir: Path) -> set[str]:
    """Images that belong to the training or validation part of the leaky split."""
    seen: set[str] = set()
    for name in ("train.jsonl", "validation.jsonl"):
        path = folder_split_dir / name
        if path.is_file():
            seen.update(json.loads(line)["image"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return seen


def analyse(truth: list[str], pred_clean: list[str], pred_leaky: list[str], groups: list[bool],
            resamples: int, seed: int) -> dict:
    """``groups[i]`` is True when image i was seen by the leaky model."""
    result = {}
    for name, wanted in (("seen_by_leaky_model", True), ("unseen_by_both", False)):
        indices = [i for i, flag in enumerate(groups) if flag == wanted]
        if not indices:
            continue
        y = [truth[i] for i in indices]
        c = [pred_clean[i] for i in indices]
        l = [pred_leaky[i] for i in indices]
        mc, ml = classification_metrics(y, c), classification_metrics(y, l)
        correct_c = [p == t for p, t in zip(c, y)]
        correct_l = [p == t for p, t in zip(l, y)]
        only_c = sum(1 for a, b in zip(correct_c, correct_l) if a and not b)
        only_l = sum(1 for a, b in zip(correct_c, correct_l) if b and not a)
        result[name] = {
            "n": len(indices),
            "clean": {"accuracy": mc["accuracy"], "macro_f1": mc["macro_f1"], "per_class": mc["per_class"]},
            "leaky": {"accuracy": ml["accuracy"], "macro_f1": ml["macro_f1"], "per_class": ml["per_class"]},
            "mcnemar_exact_p": mcnemar_exact(only_c, only_l),
            "clean_minus_leaky": paired_bootstrap(y, c, l, resamples, seed),
        }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired leak-inflation analysis.")
    parser.add_argument("--clean-model", required=True, help="Prediction-set name of the event-split model")
    parser.add_argument("--leaky-model", required=True, help="Prediction-set name of the folder-split model")
    parser.add_argument("--split", default="test")
    parser.add_argument("--folder-split-dir", default="data/processed_folder_split")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args(argv)

    files = {"train": "train.jsonl", "validation": "validation.jsonl", "test": "test.jsonl"}
    records = [json.loads(l) for l in (Path("data/processed") / files[args.split]).read_text(
        encoding="utf-8").splitlines() if l.strip()]
    rows_c, _ = load(args.clean_model, args.split, records)
    rows_l, _ = load(args.leaky_model, args.split, records)
    both = {r["image"] for r in rows_c} & {r["image"] for r in rows_l}
    records = [r for r in records if r["image"] in both]
    rows_c, _ = load(args.clean_model, args.split, records)
    rows_l, _ = load(args.leaky_model, args.split, records)

    seen = seen_images(Path(args.folder_split_dir))
    groups = [r["image"] in seen for r in records]
    truth = [extract_answer(r)["scene_label"] for r in records]
    result = analyse(truth, scene_predictions(rows_c), scene_predictions(rows_l), groups, args.resamples, args.seed)
    report = {"clean_model": args.clean_model, "leaky_model": args.leaky_model, "split": args.split,
              "n": len(records), "n_seen_by_leaky_model": sum(groups), "groups": result}
    output = Path("outputs/reports") / f"leak_inflation_{args.clean_model}_vs_{args.leaky_model}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Images: {len(records)}; seen by the leaky model during training/validation: {sum(groups)}")
    for name, block in result.items():
        print(f"\n[{name}] n={block['n']}")
        print(f"  event-split model : accuracy {block['clean']['accuracy']:.4f}  macro-F1 {block['clean']['macro_f1']:.4f}")
        print(f"  folder-split model: accuracy {block['leaky']['accuracy']:.4f}  macro-F1 {block['leaky']['macro_f1']:.4f}")
        print(f"  McNemar exact p = {block['mcnemar_exact_p']:.3g}")
        acc = block["clean_minus_leaky"]["accuracy"]
        print(f"  paired difference (event-split minus folder-split) accuracy {acc['difference_a_minus_b']:+.4f}  "
              f"95% CI [{acc['ci95_low']:+.4f}, {acc['ci95_high']:+.4f}]"
              + ("  *" if acc["ci_excludes_zero"] else ""))
    print("\n* = the 95% confidence interval of the paired difference excludes zero.")
    print(f"Report saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
