"""Consolidated report of the v2 reviewer-fix experiments.

    python scripts/build_v2_report.py

Reads whatever v2 result files exist and writes
outputs/report/v2_fixes_report.md. Missing sections say which v2 cmd file
produces them. No GPU, no network.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path("outputs/report/v2_fixes_report.md")
R = Path("outputs/reports")
M = Path("outputs/metrics")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def f(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def pct(value, digits: int = 1) -> str:
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def diff_cell(entry: dict, metric: str = "accuracy") -> str:
    if not entry:
        return "n/a"
    d = entry["paired_bootstrap"][metric]
    return f"{d['difference_a_minus_b']:+.3f} [{d['ci95_low']:+.3f}, {d['ci95_high']:+.3f}]"


def table(headers: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return lines


def main() -> int:
    L: list[str] = ["# ForFire v2: reviewer-fix experiments", "",
                    "Generated automatically from the saved v2 result files. Every number is copied from a file; "
                    "nothing is typed by hand.", ""]

    # ---------------------------------------------------------------- Fix A
    L += ["## Fix A. Format compliance vs scene understanding (valid-only comparison)", ""]
    valid = load(R / "valid_only_comparison.json")
    if valid:
        rows = []
        for name, m in valid["models"].items():
            rows.append([name, f"{m['schema_valid']}/{m['n']}", pct(m["schema_valid_rate"]), f(m["accuracy_all"]),
                         f(m["accuracy_among_valid"]), f(m["macro_f1_among_valid"])])
        L += table(["Model", "Schema-valid", "Schema-valid rate", "Accuracy (all images)", "Accuracy among valid", "Macro-F1 among valid"], rows)
        L.append("")
        L.append("Paired comparison restricted to images where BOTH models produced a schema-valid output:")
        L.append("")
        prow = []
        for key, p in valid["pairs"].items():
            if key.endswith("_vs_base"):
                prow.append([key.removesuffix("_vs_base"), p["n_both_valid"], f(p["accuracy_a"]), f(p["accuracy_b"]),
                             f"{p['accuracy_difference']:+.3f} [{p['ci95_low']:+.3f}, {p['ci95_high']:+.3f}]",
                             f"{p['mcnemar_exact_p']:.3g}"])
        L += table(["Model", "n (both valid)", "Accuracy model", "Accuracy base", "Difference", "McNemar p"], prow)
    else:
        L.append("_Not run yet: double-click `v2_10_FIX_A_valid_only.cmd`._")
    L.append("")

    # ---------------------------------------------------------------- Fix B
    L += ["## Fix B. Repeat seeds of the vision+language model", ""]
    seeds = load(R / "visionlora_seed_variance.json")
    if seeds:
        rows = [[s["seed"], f(s["accuracy"]), f(s["macro_f1"]), f(s["fire_only_recall"]), pct(s["schema_valid_rate"]),
                 f(s["leak_free_accuracy"])] for s in seeds["seeds"]]
        L += table(["Seed", "Accuracy", "Macro-F1", "Fire-only recall", "Schema-valid", "Leak-free accuracy"], rows)
        L.append("")
        sm = seeds["summary"]
        L.append(f"- Seeds present: {sm['n_seeds']}; accuracy mean {f(sm['accuracy_mean'], 4)} (sd {f(sm['accuracy_sd'], 4)}), "
                 f"range {f(sm['accuracy_min'], 4)}-{f(sm['accuracy_max'], 4)}; macro-F1 mean {f(sm['macro_f1_mean'], 4)} "
                 f"(sd {f(sm['macro_f1_sd'], 4)}).")
        for name, entry in seeds["comparisons_vs_reference"].items():
            for subset, e in entry.items():
                L.append(f"- {name} vs {seeds['reference']} ({subset}, n={e['n']}): accuracy "
                         f"{e['accuracy_difference']:+.4f} [{e['ci95_low']:+.4f}, {e['ci95_high']:+.4f}], "
                         f"McNemar p = {e['mcnemar_exact_p']:.3g}.")
        if sm["n_seeds"] < 3:
            L.append("- _Note: fewer than three seeds are present; run the remaining seed steps._")
    else:
        L.append("_Not run yet: double-click `v2_20_FIX_B_vision_seeds.cmd`._")
    L.append("")

    # ---------------------------------------------------------------- Fix C
    L += ["## Fix C. Protocol-matched evaluation of the headline model (one image at a time)", ""]
    single = load(M / "full_e1_visionlora_test.json")
    batched = load(M / "full_e1_visionlora_b8_test.json")
    if single:
        rows = []
        for label, data in (("Base (single, existing)", load(M / "base_test.json")),
                            ("Vision+language, single-image", single),
                            ("Vision+language, batched-8 (existing)", batched)):
            if not data:
                continue
            a = data["all"]
            sc = a["scene_classification"]
            sci = a.get("scene_confidence_intervals_95", {}).get("accuracy", {})
            lat = (a.get("efficiency") or {}).get("latency_seconds", {}).get("median")
            rows.append([label, a["n"], f(sc["accuracy"]), f"[{f(sci.get('low'))}, {f(sci.get('high'))}]",
                         f(sc["macro_f1"]), f(lat, 1) if lat is not None else "n/a"])
        L += table(["Evaluation", "n", "Accuracy", "95% CI", "Macro-F1", "Median latency (s)"], rows)
        L.append("")
        for fn, label in (("comparison_full_e1_visionlora_vs_base_test.json", "Vision+language single vs base (both single-image)"),
                          ("comparison_full_e1_visionlora_vs_full_e1_visionlora_b8_test.json", "Single-image vs batched-8 protocol, same model")):
            data = load(R / fn)
            if data:
                L.append(f"- {label}: accuracy {diff_cell(data['all'])} (n={data['all']['n']}), "
                         f"McNemar p = {data['all']['mcnemar_exact_p']:.3g}; leak-free {diff_cell(data['leak_free'])}.")
    else:
        L.append("_Not run yet: double-click `v2_30_FIX_C_single_protocol.cmd`._")
    L.append("")

    # ---------------------------------------------------------------- Fix D
    L += ["## Fix D. Training-time audit (repeat timing of the language-only run)", ""]
    timing = load(R / "training_time_audit.json")
    if timing:
        rows = []
        for r in timing["runs"]:
            rows.append([r["run_id"], "yes" if r["vision_lora"] else "no", r["seed"], r["steps"], f(r["minutes"], 1),
                         f(r["seconds_per_step"], 2), f"{r['total_flos']:.2e}" if r["total_flos"] else "n/a",
                         f(r["train_loss_epoch"], 3), f(r["peak_allocated_gb"], 2)])
        L += table(["Run", "Vision LoRA", "Seed", "Steps", "Minutes", "s/step", "Total FLOPs", "Epoch train_loss", "Peak GB"], rows)
        L.append("")
        if timing.get("ratios"):
            for key, value in timing["ratios"].items():
                L.append(f"- {key}: {value}")
        if "full_e1_native_r8_retime" not in {r["run_id"] for r in timing["runs"]}:
            L.append("- _Note: the repeat timing run `full_e1_native_r8_retime` is not present yet._")
    else:
        L.append("_Not run yet: double-click `v2_40_FIX_D_training_time.cmd`._")
    L.append("")

    # ---------------------------------------------------------------- Fix E
    L += ["## Fix E. YOLO confidence threshold tuned on validation", ""]
    sweep = load(R / "yolo_threshold_sweep.json")
    if sweep:
        L.append(f"- Validation records: {sweep['validation_records']}; threshold chosen on validation: "
                 f"**{sweep['chosen_threshold']:.2f}** (old fixed value {sweep['old_threshold']:.2f}).")
        L.append(f"- Test accuracy at chosen threshold: {f(sweep['test_at_chosen']['accuracy'])} "
                 f"(95% CI [{f(sweep['test_at_chosen']['accuracy_ci'][0])}, {f(sweep['test_at_chosen']['accuracy_ci'][1])}]), "
                 f"macro-F1 {f(sweep['test_at_chosen']['macro_f1'])}; at old threshold: {f(sweep['test_at_old']['accuracy'])}.")
        L.append("")
        rows = [[f"{row['threshold']:.2f}", f(row["accuracy"]), f(row["macro_f1"])] for row in sweep["validation_sweep"]]
        L += table(["Threshold", "Validation accuracy", "Validation macro-F1"], rows)
        L.append("")
        for fn, label in (("comparison_full_e1_visionlora_b8_vs_yolo26n_dfire_tuned_test.json", "Vision+language batched vs tuned detector"),
                          ("comparison_full_e1_visionlora_vs_yolo26n_dfire_tuned_test.json", "Vision+language single vs tuned detector"),
                          ("comparison_yolo26n_dfire_tuned_vs_full_e1_native_r8_b8_test.json", "Tuned detector vs language-only LoRA")):
            data = load(R / fn)
            if data:
                L.append(f"- {label}: accuracy {diff_cell(data['all'])} (n={data['all']['n']}), "
                         f"McNemar p = {data['all']['mcnemar_exact_p']:.3g}; leak-free {diff_cell(data['leak_free'])}.")
    else:
        L.append("_Not run yet: double-click `v2_50_FIX_E_yolo_tuning.cmd`._")
    L.append("")

    # ---------------------------------------------------------------- Fix F
    L += ["## Fix F. Annotation audit sheet and external / hard-negative evaluation", ""]
    audit = load(Path("outputs/audit/audit_manifest.json"))
    if audit:
        L.append(f"- Audit sheet built from `{audit['predictions_used']}`: {audit['random_sample']} random test images + "
                 f"{audit['error_sample']} schema-valid model errors (error pool {audit['error_pool']}); "
                 f"{audit['total']} rows in `{audit['csv']}` with sheets {', '.join(audit['sheets'])}.")
        L.append("- Human step still open: fill `audit_verdict` and `audit_notes` in that CSV.")
    else:
        L.append("_Not run yet: double-click `v2_60_FIX_F_audit_sheet.cmd`._")
    external_files = sorted(R.glob("external_*.json"))
    if external_files:
        for path in external_files:
            data = json.loads(path.read_text(encoding="utf-8"))
            sc = data["scene_classification"]
            L.append(f"- External set `{data['name']}` (n={data['n']}): accuracy {f(sc['accuracy'])}, macro-F1 {f(sc['macro_f1'])}, "
                     f"schema-valid {pct(data['schema_valid_rate'])}; fire recall {f(data['fire_flag']['recall'])} "
                     f"FPR {f(data['fire_flag']['false_positive_rate'])}; smoke recall {f(data['smoke_flag']['recall'])} "
                     f"FPR {f(data['smoke_flag']['false_positive_rate'])}.")
    else:
        L.append("- External / hard-negative set: _not provided yet_. Put images in `data/external/images` and labels in "
                 "`data/external/labels.csv`, then double-click `v2_61_FIX_F_eval_external_set.cmd`.")
    L.append("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
