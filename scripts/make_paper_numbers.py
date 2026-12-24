"""Generate paper/numbers.tex: every number used in the manuscript as a LaTeX command.

    python scripts/make_paper_numbers.py

Each command reads one saved result file. When a result does not exist yet the
command expands to a bold placeholder, so the manuscript can be compiled at any
stage and nothing is ever typed by hand. Re-run after each experiment finishes.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

OUT = Path("paper/numbers.tex")

# Total parameters of the base model, from its model card (safetensors metadata of
# Qwen/Qwen3-VL-2B-Instruct on Hugging Face). The 4-bit build that is loaded locally
# stores its weights packed, so the count cannot be read from the local files.
MODEL_PARAMETERS = 2_127_532_032


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.is_file() else []


def pct(value: float | None, digits: int = 1) -> str:
    return None if value is None else f"{100 * value:.{digits}f}\\%"


def num(value: float | None, digits: int = 3) -> str | None:
    return None if value is None else f"{value:.{digits}f}"


def integer(value: int | None) -> str | None:
    return None if value is None else f"{value:,}"


def ci(low, high, digits: int = 3) -> str | None:
    return None if low is None or high is None else f"[{low:.{digits}f}, {high:.{digits}f}]"


def mcnemar_log10_p(b: int, c: int) -> float:
    """log10 of the two-sided exact McNemar p-value, computed without underflow.

    Same definition as scripts/export_report.py (twice the smaller tail of a
    symmetric binomial over the discordant pairs), summed in exact integers.
    """
    import math

    n = b + c
    if n == 0:
        return 0.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    shift = max(tail.bit_length() - 53, 0)
    log10_tail = shift * math.log10(2) + math.log10(tail >> shift)
    return math.log10(2) + log10_tail - n * math.log10(2)


def pval(value: float | None, b: int | None = None, c: int | None = None) -> str | None:
    """Format a p-value as a relation for math mode: ``= 0.045`` or ``< 10^{-474}``.

    For very lopsided discordant pairs the exact McNemar p-value underflows to
    0 in floating point. A p-value is never zero, so the bound is recomputed
    from the two discordant counts (``b`` correct for A only, ``c`` for B only).
    """
    if value is None:
        return None
    if value == 0:
        if b is None or c is None:
            return None
        exponent = int(-mcnemar_log10_p(b, c) - 1e-6)
        return f"< 10^{{-{exponent}}}" if exponent >= 1 else "= 1"
    if value < 1e-4:
        mantissa, exponent = f"{value:.2e}".split("e")
        return f"= {mantissa}\\times10^{{{int(exponent)}}}"
    return f"= {value:.3g}"


def pp(value: float | None, digits: int = 1) -> str | None:
    """A proportion as percentage points.

    A difference between two proportions is a fraction in the result files; the
    manuscript reports it in percentage points.
    """
    if value is None:
        return None
    return f"{100 * value:.{digits}f}"


def pp_digits(values: list, digits: int = 1) -> int:
    """The number of decimals at which none of the values that is not zero prints as ``0.0``.

    Keeps an interval from reading as if it touched zero when it does not.
    """
    if any(pp(v, digits) in ("-0.0", "0.0") and v != 0 for v in values if v is not None):
        return digits + 1
    return digits


def ci_pp(low, high) -> str | None:
    if low is None or high is None:
        return None
    digits = pp_digits([low, high])
    return f"[{pp(low, digits)}, {pp(high, digits)}]"


def adapter_parameters(path: Path) -> dict:
    """Count trainable LoRA parameters in a safetensors adapter, split into vision tower and the rest."""
    import struct

    if not path.is_file():
        return {}
    with path.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    dtype_bytes = {"F32": 4, "F16": 2, "BF16": 2, "I32": 4, "I8": 1}
    total = vision = 0
    tensors = vision_tensors = 0
    for key, meta in header.items():
        if key == "__metadata__" or "lora_" not in key:
            continue
        size = meta["data_offsets"][1] - meta["data_offsets"][0]
        count = size // dtype_bytes.get(meta.get("dtype", "F32"), 4)
        total += count
        tensors += 1
        if "visual" in key:
            vision += count
            vision_tensors += 1
    return {"total": total, "vision": vision, "tensors": tensors, "vision_tensors": vision_tensors}


def annotation_defects(manifest: dict, root: Path, tolerance: float) -> dict:
    """Count the malformed boxes of the excluded images with the validator's own rules.

    The rules and their order are those of forfire.data.annotations.parse_label_text:
    a box is reported once, under the first rule it breaks.
    """
    counts = {"non_positive": 0, "negative": 0, "wider_than_image": 0, "outside": 0}
    overshoot = 0.0
    for entry in manifest.get("entries", []):
        if not entry.get("excluded"):
            continue
        for raw in (root / entry["label"]).read_text(encoding="utf-8").splitlines():
            parts = raw.split()
            if len(parts) != 5:
                continue
            x, y, w, h = (float(item) for item in parts[1:])
            if w <= 0 or h <= 0:
                counts["non_positive"] += 1
                counts["negative"] += int(w < 0 or h < 0)
                continue
            if not (-tolerance <= x <= 1 + tolerance and -tolerance <= y <= 1 + tolerance):
                counts["outside"] += 1
                continue
            edge = max(x + w / 2 - 1, y + h / 2 - 1, w / 2 - x, h / 2 - y)
            if w > 1 + tolerance or h > 1 + tolerance:
                counts["wider_than_image"] += 1
            elif edge > tolerance:
                counts["outside"] += 1
            else:
                continue
            overshoot = max(overshoot, edge)
    counts["reaching_past_edge"] = counts["outside"] + counts["wider_than_image"]
    counts["total"] = counts["reaching_past_edge"] + counts["non_positive"]
    counts["max_overshoot"] = overshoot
    return counts


class Macros:
    def __init__(self) -> None:
        self.lines: list[str] = ["% Generated by scripts/make_paper_numbers.py - do not edit by hand."]
        self.position: dict[str, int] = {}

    def add(self, name: str, value) -> None:
        line = (f"\\newcommand{{\\{name}}}{{{value}}}" if isinstance(value, str)
                else f"\\newcommand{{\\{name}}}{{\\pending{{{name}}}}}")
        if name in self.position:
            self.lines[self.position[name]] = line
        else:
            self.position[name] = len(self.lines)
            self.lines.append(line)


def main() -> int:
    m = Macros()
    summary = load(Path("data/processed/vlm_data_summary.json")) or {}
    events = load(Path("outputs/reports/split_events.json")) or {}
    leak = load(Path("outputs/reports/leak_free_test_images.json")) or {}
    dup = load(Path("outputs/reports/duplicates.json")) or {}
    ft = load(Path("outputs/metrics/full_e1_native_r8_test.json"))
    base = load(Path("outputs/metrics/base_test.json"))
    comparison = load(Path("outputs/reports/comparison_full_e1_native_r8_vs_base_test.json"))
    registry = {r["run_id"]: r for r in (load(Path("outputs/experiments.json")) or [])}
    run = registry.get("full_e1_native_r8", {})
    result = run.get("result", {})
    stability = load(Path("outputs/reports/decoding_stability.json"))
    inflation = load(Path("outputs/reports/leak_inflation_full_e1_native_r8_b8_vs_full_e1_foldersplit_b8.json"))
    # The headline model is read from the one-image-at-a-time evaluation, the protocol the base
    # and language-only models were evaluated with. The batched files (…_b8) feed only
    # comparisons in which every model on both sides was evaluated with batches of eight.
    vis = load(Path("outputs/metrics/full_e1_visionlora_test.json"))
    seed_run = load(Path("outputs/metrics/full_e1_native_r8_seed2_b8_test.json"))
    res_run = load(Path("outputs/metrics/full_e1_r512_b8_test.json"))
    leak_run = load(Path("outputs/metrics/full_e1_foldersplit_b8_test.json"))
    yolo = load(Path("outputs/metrics/yolo26n_dfire_test.json"))
    yolo_record = (load(Path("runs/detect/outputs/yolo/yolo26n_dfire/baseline_record.json"))
                   or load(Path("outputs/reports/yolo26n_dfire_test.json")))
    vis_registry = registry.get("full_e1_visionlora", {})
    vis_result = vis_registry.get("result", {})
    vis_loss = vis_result.get("loss", {})
    res_registry = registry.get("full_e1_r512", {})
    res_result = res_registry.get("result", {})

    # ---------------------------------------------------------------- dataset
    manifest = load(Path("data/processed/manifest.json")) or {}
    entries = manifest.get("entries", [])
    m.add("nImages", integer(len(entries)))

    # Source groups, by file-name prefix (the repository README describes the same three prefixes).
    def source_group(image: str) -> str:
        name = Path(image).name
        return "PublicDataset" if name.startswith("PublicDataset") else name[:3]

    groups = Counter(source_group(e["image"]) for e in entries)
    m.add("groupAof", integer(groups.get("AoF")))
    m.add("groupWeb", integer(groups.get("WEB")))
    m.add("groupPublic", integer(groups.get("PublicDataset")))
    m.add("nEvents", integer(events.get("events_total")))
    m.add("eventsFolder", integer(events.get("events_in_several_splits", {}).get("directories")))
    m.add("eventsLists", integer(events.get("events_in_several_splits", {}).get("lists")))
    excluded = summary.get("excluded", {})
    m.add("nExcluded", integer(sum(excluded.values()) if excluded else None))
    m.add("nExcludedInvalid", integer(excluded.get("invalid_annotations")))
    m.add("nClipped", integer(summary.get("boxes_clipped_to_edge")))
    m.add("exactDuplicates", integer((dup.get("exact") or {}).get("groups")))
    sweep = ((dup.get("near") or {}).get("threshold_sweep")) or {}
    m.add("testLeakZero", integer((sweep.get("0") or {}).get("images_per_split", {}).get("test")))
    m.add("testLeakOne", integer((sweep.get("1") or {}).get("images_per_split", {}).get("test")))
    m.add("testLeakFive", integer((sweep.get("5") or {}).get("images_per_split", {}).get("test")))
    m.add("crossPairsFolder", integer(((load(Path("outputs/reports/duplicates_lists.json")) or {}).get("near") or {}).get("cross_split_pairs")))
    free = leak.get("leak_free_test_images", {}).get("1")
    # 2,240 test images have no near-duplicate; 2,141 of them are both usable and within the context limit.
    m.add("leakFreeRaw", integer(len(free) if free else None))
    m.add("nTestImages", integer(leak.get("test_images_total")))
    m.add("testUsable", integer((((summary.get("dataset_summary") or {}).get("splits") or {}).get("test") or {}).get("usable_images")))
    splits = summary.get("splits", {})
    for key, prefix in (("train", "train"), ("val", "val"), ("test", "test")):
        block = splits.get(key, {})
        m.add(f"n{prefix.capitalize()}Records", integer(block.get("records")))
        scene = block.get("scene_labels", {})
        total = block.get("records") or 0
        m.add(f"{prefix}SceneSupport", integer(scene.get("fire_and_smoke")))
        for label, short in (("fire_and_smoke", "Both"), ("smoke_only", "SmokeOnly"), ("fire_only", "FireOnly"), ("neither", "Neither")):
            m.add(f"{prefix}Pct{short}", pct(scene.get(label, 0) / total if total else None))
        m.add(f"{prefix}MaxTokens", integer(block.get("answer_chars_max")))
    counts = load(Path("data/processed/token_counts.json")) or {}
    train_images = [r["image"] for r in jsonl(Path("data/processed/train.jsonl"))]
    totals = [counts[i]["total_tokens"] for i in train_images if i in counts]
    if totals:
        ordered = sorted(totals)
        m.add("trainTokensMedian", integer(statistics.median(totals)))
        m.add("trainTokensPctOver", pct(sum(t > 2048 for t in totals) / len(totals)))
        m.add("trainTokensMax", integer(max(totals)))
    else:
        for name in ("trainTokensMedian", "trainTokensPctOver", "trainTokensMax"):
            m.add(name, None)

    # Where the leak-free subset loses images between the hash search and the evaluation.
    test_records = jsonl(Path("data/processed/test.jsonl"))
    free_set = set(free or [])
    record_images = {r["image"] for r in test_records}
    m.add("leakFreeNotUsable", integer(len(free_set - record_images) if free_set else None))
    m.add("leakFreeTooLong", integer(sum(1 for r in test_records if r["image"] in free_set
                                         and counts.get(r["image"], {}).get("prompt_tokens", 0) > 2048) if free_set else None))

    # Event sizes, from the manifest shipped with the dataset.
    shipped = Path("dfire/split_manifest.csv")
    if shipped.is_file():
        import csv
        with shipped.open(encoding="utf-8", newline="") as handle:
            sizes = Counter(row["event_id"] for row in csv.DictReader(handle))
        common_size, common_count = Counter(sizes.values()).most_common(1)[0]
        m.add("eventFrames", integer(common_size))
        m.add("eventsFullSize", integer(common_count))
        m.add("eventsFewerFrames", integer(sum(count for size, count in Counter(sizes.values()).items() if size < common_size)))
    else:
        m.add("eventFrames", None)
        m.add("eventsFullSize", None)
        m.add("eventsFewerFrames", None)

    # Malformed boxes in the excluded images.
    import yaml
    tolerance = float(yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))["dataset"]["box_tolerance"])
    defects = annotation_defects(manifest, Path("dfire"), tolerance) if manifest.get("entries") else {}
    m.add("nBadBoxes", integer(defects.get("total")))
    m.add("nBoxesPastEdge", integer(defects.get("reaching_past_edge")))
    m.add("nBoxesZeroSize", integer(defects.get("non_positive")))
    m.add("nBoxesNegativeSize", integer(defects.get("negative")))
    m.add("nBoxesWiderThanImage", integer(defects.get("wider_than_image")))
    m.add("maxOvershootPct", pct(defects.get("max_overshoot")))

    # Near-identical pairs across splits, for each of the two partitions (hash distance <= 5).
    lists_pairs = ((load(Path("outputs/reports/duplicates.json")) or {}).get("near") or {})
    folder_pairs = ((load(Path("outputs/reports/folder_layout/duplicates.json")) or {}).get("near") or {})
    m.add("crossPairsLists", integer(lists_pairs.get("cross_split_pairs")))
    m.add("crossPairsFolder", integer(folder_pairs.get("cross_split_pairs")))
    # Test images with an identical-hash match in training or validation, per partition.
    folder_leak = load(Path("outputs/reports/folder_layout/leak_free_test_images.json")) or {}
    m.add("folderTestImages", integer(folder_leak.get("test_images_total")))
    m.add("folderTestLeakZero", integer((folder_leak.get("test_images_total") or 0) - len((folder_leak.get("leak_free_test_images") or {}).get("0") or []))
                               if folder_leak else None)

    # --------------------------------------------------------------- training
    loss = result.get("loss", {})
    m.add("trainExamples", integer(result.get("examples_seen")))
    m.add("trainSteps", integer(result.get("optimizer_steps")))
    m.add("trainMinutes", num((result.get("seconds") or 0) / 60, 0))
    m.add("trainSecPerImage", num(result.get("seconds_per_example"), 2))
    m.add("trainPeakGB", num((result.get("gpu_memory") or {}).get("peak_allocated_gb"), 2))
    m.add("trainFirstLoss", num(loss.get("first_logged_loss"), 2))
    m.add("trainLastLoss", num(loss.get("last_logged_loss"), 2))
    m.add("trainMedianLoss", num(loss.get("median_second_half_loss"), 2))
    m.add("adapterSizeMB", num(((ft or {}).get("all", {}).get("efficiency", {}) or {}).get("adapter_size_mb"), 0))
    m.add("visTrainMinutes", num((vis_result.get("seconds") or 0) / 60, 0))
    m.add("visTrainSeconds", integer(round(vis_result["seconds"]) if vis_result.get("seconds") else None))
    m.add("visTrainSecPerImage", num(vis_result.get("seconds_per_example"), 2))
    m.add("visTrainPeakGB", num((vis_result.get("gpu_memory") or {}).get("peak_allocated_gb"), 2))
    m.add("visTrainFirstLoss", num(vis_loss.get("first_logged_loss"), 2))
    m.add("visTrainLastLoss", num(vis_loss.get("last_logged_loss"), 2))
    m.add("visTrainMedianLoss", num(vis_loss.get("median_second_half_loss"), 2))
    vis_params = adapter_parameters(Path("outputs/adapters/full_e1_visionlora/adapter_model.safetensors"))
    m.add("visTrainableParams", num(vis_params.get("total", 0) / 1e6 if vis_params else None, 2))
    m.add("visParamSharePct", pct(vis_params.get("total", 0) / MODEL_PARAMETERS if vis_params else None, 2))
    m.add("visVisualParams", num(vis_params.get("vision", 0) / 1e6 if vis_params else None, 2))
    m.add("visVisionTensors", integer(vis_params.get("vision_tensors")))
    m.add("visAdapterMB", num(((vis or {}).get("all", {}).get("efficiency", {}) or {}).get("adapter_size_mb"), 0))
    m.add("resTrainMinutes", num((res_result.get("seconds") or 0) / 60, 0))
    m.add("resTrainPeakGB", num((res_result.get("gpu_memory") or {}).get("peak_allocated_gb"), 2))

    preflight = load(Path("outputs/reports/preflight.json")) or {}
    m.add("trainableParams", num((preflight.get("lora") or {}).get("trainable_millions"), 2))
    m.add("langParamSharePct", pct(((preflight.get("lora") or {}).get("trainable_millions") or 0) * 1e6 / MODEL_PARAMETERS, 2))
    m.add("modelParamsB", num(MODEL_PARAMETERS / 1e9, 2))

    # ------------------------------------------------------------ evaluations
    def metrics(prefix: str, data) -> None:
        if not data or "all" not in data:
            for name in ("Acc", "AccCI", "MacroF", "MacroFCI", "Invalid", "SchemaRate", "FireRecall", "FireRecallCI",
                         "FireFPR", "FireFPRCI", "FirePrecision", "SmokeRecall", "SmokeRecallCI", "SmokeFPR", "SmokeFPRCI",
                         "SmokePrecision", "FireBoxP", "FireBoxR", "SmokeBoxP", "SmokeBoxR", "FireBoxPStrict",
                         "FireBoxRStrict", "SmokeBoxPStrict", "SmokeBoxRStrict", "RecallFireOnly", "RecallSmokeOnly",
                         "RecallBoth", "RecallNeither", "HallucImages", "CapHits", "SupportFireOnly", "SupportSmokeOnly",
                         "SupportBoth", "SupportNeither", "N"):
                m.add(prefix + name, None)
            return
        block = data["all"]
        scene = block["scene_classification"]
        sci = block.get("scene_confidence_intervals_95", {})
        f, s = block.get("fire_flag", {}), block.get("smoke_flag", {})
        fci, sci_ = block.get("fire_flag_confidence_intervals_95", {}), block.get("smoke_flag_confidence_intervals_95", {})
        loc = block.get("localization", {})
        per = scene["per_class"]
        structured = block.get("structured_output", {})
        values = {
            "Acc": num(scene["accuracy"]), "AccCI": ci(sci.get("accuracy", {}).get("low"), sci.get("accuracy", {}).get("high")),
            "MacroF": num(scene["macro_f1"]), "MacroFCI": ci(sci.get("macro_f1", {}).get("low"), sci.get("macro_f1", {}).get("high")),
            "Invalid": integer(scene["invalid_predictions"]),
            "SchemaRate": pct(structured.get("schema_valid_rate")),
            "FireRecall": num(f.get("recall")), "FireRecallCI": ci(fci.get("recall", {}).get("low"), fci.get("recall", {}).get("high")),
            "FireFPR": num(f.get("false_positive_rate")), "FireFPRCI": ci(fci.get("false_positive_rate", {}).get("low"), fci.get("false_positive_rate", {}).get("high"), 3),
            "FirePrecision": num(f.get("precision")),
            "SmokeRecall": num(s.get("recall")), "SmokeRecallCI": ci(sci_.get("recall", {}).get("low"), sci_.get("recall", {}).get("high")),
            "SmokeFPR": num(s.get("false_positive_rate")), "SmokeFPRCI": ci(sci_.get("false_positive_rate", {}).get("low"), sci_.get("false_positive_rate", {}).get("high"), 3),
            "SmokePrecision": num(s.get("precision")),
            "FireBoxP": num(loc.get("0.5", {}).get("fire", {}).get("precision")),
            "FireBoxR": num(loc.get("0.5", {}).get("fire", {}).get("recall")),
            "SmokeBoxP": num(loc.get("0.5", {}).get("smoke", {}).get("precision")),
            "SmokeBoxR": num(loc.get("0.5", {}).get("smoke", {}).get("recall")),
            "FireBoxPStrict": num(loc.get("0.75", {}).get("fire", {}).get("precision")),
            "FireBoxRStrict": num(loc.get("0.75", {}).get("fire", {}).get("recall")),
            "SmokeBoxPStrict": num(loc.get("0.75", {}).get("smoke", {}).get("precision")),
            "SmokeBoxRStrict": num(loc.get("0.75", {}).get("smoke", {}).get("recall")),
            "RecallFireOnly": num(per["fire_only"]["recall"]), "RecallSmokeOnly": num(per["smoke_only"]["recall"]),
            "RecallBoth": num(per["fire_and_smoke"]["recall"]), "RecallNeither": num(per["neither"]["recall"]),
            "SupportFireOnly": integer(per["fire_only"]["support"]), "SupportSmokeOnly": integer(per["smoke_only"]["support"]),
            "SupportBoth": integer(per["fire_and_smoke"]["support"]), "SupportNeither": integer(per["neither"]["support"]),
            "HallucImages": integer(structured.get("images_with_hallucinated_class")),
            "CapHits": integer((block.get("efficiency") or {}).get("images_hitting_token_cap")),
            "N": integer(block["n"]),
        }
        for name, value in values.items():
            m.add(prefix + name, value)

    m.add("dropTestLong", integer((ft or {}).get("records_excluded_too_long")))
    metrics("ft", ft)
    metrics("base", base)
    metrics("vis", vis)
    if vis and "all" in vis:
        scene = vis["all"]["scene_classification"]
        row = scene["confusion_matrix_rows_truth_cols_pred"][scene["confusion_matrix_labels"].index("fire_only")]
        m.add("visFireOnlyToBoth", integer(row[scene["confusion_matrix_labels"].index("fire_and_smoke")]))
        m.add("visFireOnlyInvalid", integer(row[scene["confusion_matrix_labels"].index("invalid")]))
    else:
        m.add("visFireOnlyToBoth", None)
        m.add("visFireOnlyInvalid", None)

    def leak_free(prefix: str, data) -> None:
        names = ("N", "Acc", "AccCI", "MacroF", "MacroFCI", "SchemaRate", "FireRecall", "FireFPR", "SmokeRecall", "SmokeFPR",
                 "FireBoxP", "FireBoxR", "SmokeBoxP", "SmokeBoxR")
        block = (data or {}).get("leak_free")
        if not block:
            for name in names:
                m.add(prefix + name, None)
            return
        scene = block["scene_classification"]; sci = block.get("scene_confidence_intervals_95", {}); loc = block["localization"]
        values = {"N": integer(block["n"]), "Acc": num(scene["accuracy"]),
                  "AccCI": ci(sci.get("accuracy", {}).get("low"), sci.get("accuracy", {}).get("high")),
                  "MacroF": num(scene["macro_f1"]),
                  "MacroFCI": ci(sci.get("macro_f1", {}).get("low"), sci.get("macro_f1", {}).get("high")),
                  "SchemaRate": pct(block["structured_output"]["schema_valid_rate"]),
                  "FireRecall": num(block["fire_flag"]["recall"]), "FireFPR": num(block["fire_flag"]["false_positive_rate"]),
                  "SmokeRecall": num(block["smoke_flag"]["recall"]), "SmokeFPR": num(block["smoke_flag"]["false_positive_rate"]),
                  "FireBoxP": num(loc["0.5"]["fire"]["precision"]), "FireBoxR": num(loc["0.5"]["fire"]["recall"]),
                  "SmokeBoxP": num(loc["0.5"]["smoke"]["precision"]), "SmokeBoxR": num(loc["0.5"]["smoke"]["recall"])}
        for name, value in values.items():
            m.add(prefix + name, value)

    leak_free("baseLf", base)
    if ft and "leak_free" in ft:
        block = ft["leak_free"]; scene = block["scene_classification"]; sci = block.get("scene_confidence_intervals_95", {})
        loc = block["localization"]
        m.add("ftLfN", integer(block["n"]))
        m.add("ftLfAcc", num(scene["accuracy"])); m.add("ftLfAccCI", ci(sci.get("accuracy", {}).get("low"), sci.get("accuracy", {}).get("high")))
        m.add("ftLfMacroF", num(scene["macro_f1"])); m.add("ftLfMacroFCI", ci(sci.get("macro_f1", {}).get("low"), sci.get("macro_f1", {}).get("high")))
        m.add("ftLfInvalid", integer(scene["invalid_predictions"]))
        m.add("ftLfSchemaRate", pct(block["structured_output"]["schema_valid_rate"]))
        m.add("ftLfFireRecall", num(block["fire_flag"]["recall"])); m.add("ftLfSmokeRecall", num(block["smoke_flag"]["recall"]))
        m.add("ftLfFireFPR", num(block["fire_flag"]["false_positive_rate"])); m.add("ftLfSmokeFPR", num(block["smoke_flag"]["false_positive_rate"]))
        m.add("ftLfRecallFireOnly", num(scene["per_class"]["fire_only"]["recall"]))
        m.add("ftLfFireBoxP", num(loc["0.5"]["fire"]["precision"])); m.add("ftLfFireBoxR", num(loc["0.5"]["fire"]["recall"]))
        m.add("ftLfSmokeBoxP", num(loc["0.5"]["smoke"]["precision"])); m.add("ftLfSmokeBoxR", num(loc["0.5"]["smoke"]["recall"]))
    else:
        for name in ("N", "Acc", "AccCI", "MacroF", "MacroFCI", "Invalid", "SchemaRate", "FireRecall", "SmokeRecall", "FireFPR",
                     "SmokeFPR", "RecallFireOnly", "FireBoxP", "FireBoxR", "SmokeBoxP", "SmokeBoxR"):
            m.add("ftLf" + name, None)

    # ------------------------------------------- ablation and comparison runs
    metrics("seed", seed_run)
    metrics("res", res_run)
    metrics("leak", leak_run)
    leak_free("visLf", vis)
    leak_free("seedLf", seed_run)
    leak_free("resLf", res_run)
    leak_free("leakLf", leak_run)
    m.add("baseLatMedian", num(((base or {}).get("all", {}).get("efficiency", {}) or {}).get("latency_seconds", {}).get("median"), 1))

    yolo_names = ("N", "Acc", "AccCI", "MacroF", "MacroFCI", "FireRecall", "FireFPR", "SmokeRecall", "SmokeFPR",
                  "FireBoxP", "FireBoxR", "SmokeBoxP", "SmokeBoxR", "RecallFireOnly", "RecallSmokeOnly", "RecallBoth",
                  "RecallNeither", "LatencyMedian", "LfN", "LfAcc", "LfAccCI", "LfMacroF", "LfMacroFCI",
                  "MapFifty", "MapFiftyNinetyFive", "Epochs", "Imgsz", "ConfThreshold", "Batch", "Patience")
    if yolo and "all" in yolo:
        block = yolo["all"]
        scene = block["scene_classification"]
        sci = block.get("scene_confidence_intervals_95", {})
        per = scene["per_class"]
        loc = block["localization"]["0.5"]
        lf = yolo.get("leak_free", {})
        lf_scene = lf.get("scene_classification", {})
        lf_sci = lf.get("scene_confidence_intervals_95", {})
        record_metrics = (yolo_record or {}).get("ultralytics_test_metrics", {})
        record_config = (yolo_record or {}).get("config", {})
        values = {
            "N": integer(block["n"]),
            "Acc": num(scene["accuracy"]), "AccCI": ci(sci.get("accuracy", {}).get("low"), sci.get("accuracy", {}).get("high")),
            "MacroF": num(scene["macro_f1"]), "MacroFCI": ci(sci.get("macro_f1", {}).get("low"), sci.get("macro_f1", {}).get("high")),
            "FireRecall": num(block["fire_flag"]["recall"]), "FireFPR": num(block["fire_flag"]["false_positive_rate"]),
            "SmokeRecall": num(block["smoke_flag"]["recall"]), "SmokeFPR": num(block["smoke_flag"]["false_positive_rate"]),
            "FireBoxP": num(loc["fire"]["precision"]), "FireBoxR": num(loc["fire"]["recall"]),
            "SmokeBoxP": num(loc["smoke"]["precision"]), "SmokeBoxR": num(loc["smoke"]["recall"]),
            "RecallFireOnly": num(per["fire_only"]["recall"]), "RecallSmokeOnly": num(per["smoke_only"]["recall"]),
            "RecallBoth": num(per["fire_and_smoke"]["recall"]), "RecallNeither": num(per["neither"]["recall"]),
            "LatencyMedian": num((block.get("latency_seconds") or {}).get("median"), 3),
            "LfN": integer(lf.get("n")), "LfAcc": num(lf_scene.get("accuracy")),
            "LfAccCI": ci(lf_sci.get("accuracy", {}).get("low"), lf_sci.get("accuracy", {}).get("high")),
            "LfMacroF": num(lf_scene.get("macro_f1")),
            "LfMacroFCI": ci(lf_sci.get("macro_f1", {}).get("low"), lf_sci.get("macro_f1", {}).get("high")),
            "MapFifty": num(record_metrics.get("map50")), "MapFiftyNinetyFive": num(record_metrics.get("map50_95")),
            "Epochs": integer(record_config.get("epochs")), "Imgsz": integer(record_config.get("imgsz")),
            "ConfThreshold": num(record_config.get("scene_conf_threshold"), 2),
            "Batch": integer(record_config.get("batch")), "Patience": integer(record_config.get("patience")),
        }
        for name, value in values.items():
            m.add("yolo" + name, value)
    else:
        for name in yolo_names:
            m.add("yolo" + name, None)

    # Ultralytics' own validation metrics logged during training, on the detector's validation split.
    results_csv = Path("runs/detect/yolo26n_dfire/results.csv")
    if results_csv.is_file():
        import csv
        with results_csv.open(encoding="utf-8", newline="") as handle:
            epochs = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(handle)]
        best = max(epochs, key=lambda row: float(row["metrics/mAP50-95(B)"]))
        m.add("yoloBestEpoch", integer(int(float(best["epoch"]))))
        m.add("yoloValMapFifty", num(float(best["metrics/mAP50(B)"])))
        m.add("yoloValMapFiftyNinetyFive", num(float(best["metrics/mAP50-95(B)"])))
        m.add("yoloLastValMapFifty", num(float(epochs[-1]["metrics/mAP50(B)"])))
    else:
        for name in ("yoloBestEpoch", "yoloValMapFifty", "yoloValMapFiftyNinetyFive", "yoloLastValMapFifty"):
            m.add("yolo" + name, None)

    rows = [r for r in jsonl(Path("outputs/predictions/full_e1_native_r8_test.jsonl"))
            if r.get("mode", "single") == "single" and r["seconds"] < 600]
    if rows and ft:
        eff = ft["all"]["efficiency"]
        m.add("ftLatMedian", num(eff["latency_seconds"]["median"], 1))
        m.add("ftLatPctNinetyFive", num(eff["latency_seconds"]["p95"], 0))
        m.add("ftTokensPerSecond", num(eff["generation_tokens_per_second"]["median"], 1))
        m.add("ftGenPeakGB", num((eff.get("gpu_memory") or {}).get("peak_allocated_gb"), 2))
        m.add("ftMedianTokens", integer(statistics.median(r["new_tokens"] for r in rows)))
    else:
        for name in ("ftLatMedian", "ftLatPctNinetyFive", "ftTokensPerSecond", "ftGenPeakGB", "ftMedianTokens"):
            m.add(name, None)

    # ------------------------------------------------------------- comparison
    # Differences are proportions in the result files and percentage points in the manuscript.
    # "<tag>Sig" is 1 when the 95% interval of the difference excludes zero (for \ifnum).
    comparison_fields = ("AccDiff", "AccDiffCI", "AccDiffSig", "AccGap", "MacroFDiff", "MacroFDiffCI", "MacroFDiffSig", "McNemarP",
                         "FireOnlyDiff", "FireOnlyDiffCI", "FireOnlyGap", "SmokeOnlyDiff", "SmokeOnlyDiffCI", "SmokeOnlyGap",
                         "BothDiff", "BothDiffCI", "BothGap", "CorrectAOnly", "CorrectBOnly", "N")

    def pending_comparison(tag: str) -> None:
        for prefix in (tag, tag + "Lf"):
            for field in comparison_fields:
                m.add(prefix + field, None)

    def comparison_block(tag: str, block) -> None:
        pb = (block or {}).get("paired_bootstrap", {})
        acc = pb.get("accuracy", {})
        m.add(tag + "AccDiff", pp(acc.get("difference_a_minus_b")))
        m.add(tag + "AccDiffCI", ci_pp(acc.get("ci95_low"), acc.get("ci95_high")))
        m.add(tag + "AccDiffSig", None if not block else ("1" if acc.get("ci_excludes_zero") else "0"))
        macro = pb.get("macro_f1", {})
        m.add(tag + "MacroFDiff", pp(macro.get("difference_a_minus_b")))
        m.add(tag + "MacroFDiffCI", ci_pp(macro.get("ci95_low"), macro.get("ci95_high")))
        m.add(tag + "MacroFDiffSig", None if not block else ("1" if macro.get("ci_excludes_zero") else "0"))
        m.add(tag + "McNemarP", None if not block else
              pval(block["mcnemar_exact_p"], block.get("correct_a_only"), block.get("correct_b_only")))
        for key, short in (("fire_only_recall", "FireOnly"), ("smoke_only_recall", "SmokeOnly"), ("fire_and_smoke_recall", "Both")):
            entry = pb.get(key, {})
            m.add(tag + short + "Diff", pp(entry.get("difference_a_minus_b")))
            m.add(tag + short + "DiffCI", ci_pp(entry.get("ci95_low"), entry.get("ci95_high")))
            # Size of the difference, for sentences that state a gap without its sign.
            m.add(tag + short + "Gap", pp(abs(entry.get("difference_a_minus_b"))) if entry.get("difference_a_minus_b") is not None else None)
        m.add(tag + "AccGap", pp(abs(acc.get("difference_a_minus_b"))) if acc.get("difference_a_minus_b") is not None else None)
        m.add(tag + "CorrectAOnly", integer((block or {}).get("correct_a_only")))
        m.add(tag + "CorrectBOnly", integer((block or {}).get("correct_b_only")))
        m.add(tag + "N", integer((block or {}).get("n")))

    comparison_block("cmp", (comparison or {}).get("all"))
    comparison_block("cmpLf", (comparison or {}).get("leak_free"))

    def paired(tag: str, filename: str) -> None:
        data = load(Path("outputs/reports") / filename) or {}
        comparison_block(tag, data.get("all"))
        comparison_block(tag + "Lf", data.get("leak_free"))

    # Headline comparisons: every model under the one-image-at-a-time protocol.
    paired("vb", "comparison_full_e1_visionlora_vs_base_test.json")
    paired("cv", "comparison_full_e1_visionlora_vs_full_e1_native_r8_test.json")
    paired("cy", "comparison_full_e1_visionlora_vs_yolo26n_dfire_test.json")
    paired("yn", "comparison_yolo26n_dfire_vs_full_e1_native_r8_test.json")
    # Ablations: both models under the batched protocol (the only protocol these runs were evaluated with).
    paired("sd", "comparison_full_e1_native_r8_seed2_b8_vs_full_e1_native_r8_b8_test.json")
    paired("rr", "comparison_full_e1_r512_b8_vs_full_e1_native_r8_b8_test.json")

    # ------------------------------------------------------- decoding stability
    # Reference = the batched evaluation of the language-only model; "label changes" counts the
    # images whose SCENE LABEL differed, "label or flag changes" those where the label or one of
    # the two presence flags differed.
    stability_names = ("batchLabelAgreement", "batchLabelAgreementCI", "repeatLabelAgreement", "repeatTextAgreement",
                       "batchIdenticalText", "repeatBoxIoU", "repeatBoxIoUPFive", "batchBoxIoU", "stabN", "batchLabelChanges",
                       "repeatLabelChanges", "batchLabelFlagChanges", "repeatLabelFlagChanges", "batchTextChanges",
                       "repeatTextChanges")
    for name in stability_names:
        m.add(name, None)
    if stability:
        repeat = stability["repeat_one_at_a_time_vs_saved"]
        batch = stability["batched_vs_saved"]
        images = int(repeat["images"])
        m.add("batchLabelAgreement", num(batch["same_scene_and_flags_rate"]["rate"], 3))
        m.add("repeatLabelAgreement", num(repeat["same_scene_and_flags_rate"]["rate"], 3))
        m.add("repeatTextAgreement", num(repeat["identical_text_rate"]["rate"], 3))
        m.add("batchIdenticalText", num(batch["identical_text_rate"]["rate"], 3))
        m.add("repeatBoxIoU", num(repeat["box_iou_vs_saved"]["median"], 2))
        m.add("repeatBoxIoUPFive", num(repeat["box_iou_vs_saved"].get("p05"), 2))
        m.add("batchBoxIoU", num(batch["box_iou_vs_saved"]["median"], 2))
        m.add("stabN", integer(images))
        m.add("batchLabelAgreementCI", ci(batch["same_scene_and_flags_rate"].get("ci95_low"),
                                          batch["same_scene_and_flags_rate"].get("ci95_high")))
        m.add("batchLabelChanges", integer(sum(batch.get("label_changes", {}).values())))
        m.add("repeatLabelChanges", integer(sum(repeat.get("label_changes", {}).values())))
        m.add("batchLabelFlagChanges", integer(images - round(images * batch["same_scene_and_flags_rate"]["rate"])))
        m.add("repeatLabelFlagChanges", integer(images - round(images * repeat["same_scene_and_flags_rate"]["rate"])))
        m.add("batchTextChanges", integer(images - round(images * batch["identical_text_rate"]["rate"])))
        m.add("repeatTextChanges", integer(images - round(images * repeat["identical_text_rate"]["rate"])))

    # ---------------------------------------------------------- inference cost
    # Final model, one image at a time over the whole test set; one timing that spanned an
    # interruption of the computer is left out (same rule as for the language-only model).
    for name in ("visLatMedian", "visLatPctNinetyFive", "visLatMean", "visTokensPerSecond", "visGenPeakGB",
                 "visMedianTokens", "visLatExcluded", "yoloSpeedRatio", "visLatNoObjects", "visLatOneObject",
                 "visLatFewObjects", "visLatManyObjects"):
        m.add(name, None)
    vis_rows = [r for r in jsonl(Path("outputs/predictions/full_e1_visionlora_test.jsonl"))
                if r.get("mode", "single") == "single" and r["seconds"] < 600] if vis else []
    if vis and "all" in vis and vis_rows:
        eff = vis["all"]["efficiency"]
        m.add("visLatMedian", num(eff["latency_seconds"]["median"], 1))
        m.add("visLatPctNinetyFive", num(eff["latency_seconds"]["p95"], 0))
        m.add("visLatMean", num(eff["latency_seconds"]["mean"], 1))
        m.add("visTokensPerSecond", num(eff["generation_tokens_per_second"]["median"], 1))
        m.add("visGenPeakGB", num((eff.get("gpu_memory") or {}).get("peak_allocated_gb"), 2))
        m.add("visMedianTokens", num(statistics.median(r["new_tokens"] for r in vis_rows), 0))
        m.add("visLatExcluded", integer(eff.get("latency_images_excluded_as_interrupted")))
        # Time per image by what the model has to write: nothing, one box, a few boxes, many boxes.
        def objects_of(row: dict) -> int:
            return len(row["answer"].get("objects") or []) if row.get("schema_valid") else -1

        for name, low, high in (("visLatNoObjects", 0, 0), ("visLatOneObject", 1, 1), ("visLatFewObjects", 2, 3), ("visLatManyObjects", 4, 10 ** 6)):
            times = [r["seconds"] for r in vis_rows if low <= objects_of(r) <= high]
            m.add(name, num(statistics.median(times), 1) if times else None)
    ratio = None
    if vis and "all" in vis and (yolo.get("all", {}).get("latency_seconds") or {}).get("median"):
        ratio = vis["all"]["efficiency"]["latency_seconds"]["median"] / yolo["all"]["latency_seconds"]["median"]
    # Spoken as "about N times": rounded to the nearest ten.
    m.add("yoloSpeedRatio", None if ratio is None else f"{round(ratio / 10) * 10:.0f}")

    # ------------------------------------------------------- leak inflation
    for name in ("leakSeenN", "leakUnseenN", "leakSeenClean", "leakSeenLeaky", "leakSeenDiff", "leakSeenCI", "leakUnseenClean",
                 "leakUnseenLeaky", "leakUnseenDiff", "leakUnseenCI", "leakSeenP", "leakUnseenP",
                 "leakSeenInflation", "leakUnseenInflation"):
        m.add(name, None)
    if inflation:
        groups = inflation["groups"]
        for key, tag in (("seen_by_leaky_model", "leakSeen"), ("unseen_by_both", "leakUnseen")):
            g = groups.get(key)
            if not g:
                continue
            acc = g["clean_minus_leaky"]["accuracy"]
            m.add(tag + "N", integer(g["n"])); m.add(tag + "Clean", num(g["clean"]["accuracy"])); m.add(tag + "Leaky", num(g["leaky"]["accuracy"]))
            m.add(tag + "Diff", pp(acc["difference_a_minus_b"])); m.add(tag + "CI", ci_pp(acc["ci95_low"], acc["ci95_high"]))
            m.add(tag + "Inflation", pp(abs(acc["difference_a_minus_b"])))
            m.add(tag + "P", pval(g["mcnemar_exact_p"]))
    r512_cmp = (load(Path("outputs/reports/comparison_full_e1_r512_b8_vs_full_e1_native_r8_b8_test.json")) or {}).get("all", {}).get("paired_bootstrap", {})
    m.add("rrAccDrop", pp(abs(r512_cmp.get("accuracy", {}).get("difference_a_minus_b", 0))))
    m.add("rrMacroFDrop", pp(abs(r512_cmp.get("macro_f1", {}).get("difference_a_minus_b", 0))))
    m.add("rrFireOnlyDrop", pp(abs(r512_cmp.get("fire_only_recall", {}).get("difference_a_minus_b", 0))))

    # ------------------------------------------------------------ valid-only comparison
    valid = load(Path("outputs/reports/valid_only_comparison.json")) or {}
    vo_models = valid.get("models", {})
    vo_pairs = valid.get("pairs", {})

    def valid_only(prefix: str, model_key: str, pair_key: str | None, complete_n: int | None = None) -> None:
        # A report written while an evaluation was still running covers only part of the test set;
        # such a model is reported as pending instead of with truncated numbers.
        if complete_n and (vo_models.get(model_key) or {}).get("n") != complete_n:
            model_key, pair_key = "", None
        block = vo_models.get(model_key) or {}
        pair = (vo_pairs.get(pair_key) or {}) if pair_key else {}
        values = {
            "SchemaRate": pct(block.get("schema_valid_rate")),
            "ValidN": integer(block.get("schema_valid")),
            "AccAll": num(block.get("accuracy_all")),
            "AccValid": num(block.get("accuracy_among_valid")),
            "MacroFValid": num(block.get("macro_f1_among_valid")),
        }
        if pair_key:
            both = pair.get("n_both_valid") or 0
            values.update({
                "ValidOnlyN": integer(pair.get("n_both_valid")),
                "ValidOnlyA": num(pair.get("accuracy_a")),
                "ValidOnlyB": num(pair.get("accuracy_b")),
                "ValidOnlyACorrect": integer(round((pair.get("accuracy_a") or 0) * both)) if both else None,
                "ValidOnlyBCorrect": integer(round((pair.get("accuracy_b") or 0) * both)) if both else None,
                "ValidOnlyDiff": pp(pair.get("accuracy_difference")),
                "ValidOnlyDiffCI": ci_pp(pair.get("ci95_low"), pair.get("ci95_high")),
                "ValidOnlyP": pval(pair.get("mcnemar_exact_p"), pair.get("correct_a_only"), pair.get("correct_b_only")),
                "ValidOnlyAOnly": integer(pair.get("correct_a_only")),
                "ValidOnlyBOnly": integer(pair.get("correct_b_only")),
            })
        for name, value in values.items():
            m.add(prefix + name, value)

    # Same one-image-at-a-time protocol as Tables 3 and 4.
    valid_only("voBase", "base", None)
    valid_only("voFt", "full_e1_native_r8", "full_e1_native_r8_vs_base", (ft or {}).get("all", {}).get("n"))
    valid_only("voVis", "full_e1_visionlora", "full_e1_visionlora_vs_base", (vis or {}).get("all", {}).get("n"))
    valid_only("voYolo", "yolo26n_dfire", "yolo26n_dfire_vs_base", (yolo or {}).get("all", {}).get("n"))

    # ------------------------------------------------------------ seeds of the final model
    seed_names = ("full_e1_visionlora_b8", "full_e1_visionlora_seed2_b8", "full_e1_visionlora_seed3_b8")
    seed_blocks = []
    for name in seed_names:
        data = load(Path("outputs/metrics") / f"{name}_test.json")
        if data and "all" in data:
            block = data["all"]
            scene = block["scene_classification"]
            seed_blocks.append({
                "accuracy": scene["accuracy"],
                "macro_f1": scene["macro_f1"],
                "leak_free": ((data.get("leak_free") or {}).get("scene_classification") or {}).get("accuracy"),
            })
    m.add("visSeedCount", str(len(seed_blocks) if seed_blocks else 1))
    accs = [b["accuracy"] for b in seed_blocks]
    macros = [b["macro_f1"] for b in seed_blocks]
    lf_accs = [b["leak_free"] for b in seed_blocks if b["leak_free"] is not None]
    if accs:
        m.add("visSeedAccMean", num(statistics.mean(accs)))
        m.add("visSeedAccSD", pp(statistics.stdev(accs) if len(accs) > 1 else 0.0))
        m.add("visSeedAccMin", num(min(accs)))
        m.add("visSeedAccMax", num(max(accs)))
        m.add("visSeedMacroFMean", num(statistics.mean(macros)))
        m.add("visSeedMacroFSD", pp(statistics.stdev(macros) if len(macros) > 1 else 0.0))
        m.add("visSeedLfMean", num(statistics.mean(lf_accs)) if lf_accs else None)
        m.add("visSeedLfSD", pp(statistics.stdev(lf_accs) if len(lf_accs) > 1 else 0.0) if lf_accs else None)
    else:
        for name in ("visSeedAccMean", "visSeedAccSD", "visSeedAccMin", "visSeedAccMax",
                     "visSeedMacroFMean", "visSeedMacroFSD", "visSeedLfMean", "visSeedLfSD"):
            m.add(name, None)
    for tag, name in (("visSeedTwo", "full_e1_visionlora_seed2_b8"), ("visSeedThree", "full_e1_visionlora_seed3_b8")):
        scene = ((load(Path("outputs/metrics") / f"{name}_test.json") or {}).get("all") or {}).get("scene_classification") or {}
        m.add(tag + "Acc", num(scene.get("accuracy")))
    for tag, filename in (("sTwo", "comparison_full_e1_visionlora_seed2_b8_vs_full_e1_visionlora_b8_test.json"),
                          ("sThree", "comparison_full_e1_visionlora_seed3_b8_vs_full_e1_visionlora_b8_test.json")):
        done = (Path("outputs/reports") / filename).is_file()
        m.add(tag + "CompareDone", "1" if done else "0")
        if done:
            paired(tag, filename)

    # ------------------------------------------------------------ decoding protocols
    # The same adapter under both decoding protocols: one image at a time against batches of eight.
    protocol_cmp = Path("outputs/reports/comparison_full_e1_visionlora_vs_full_e1_visionlora_b8_test.json")
    if protocol_cmp.is_file():
        paired("sb", protocol_cmp.name)
    else:
        pending_comparison("sb")

    # ------------------------------------------------------------ training time of every run
    audit = load(Path("outputs/reports/training_time_audit.json")) or {}
    audit_runs = {r["run_id"]: r for r in audit.get("runs", [])}

    language_runs = [audit_runs.get(name) for name in ("full_e1_native_r8", "full_e1_native_r8_seed2", "full_e1_native_r8_retime")]
    language_runs = [r for r in language_runs if r]
    # The first vision+language run is the one whose wall-clock time is not reproduced by its two sibling runs.
    vision_siblings = [audit_runs.get(name) for name in ("full_e1_visionlora_seed2", "full_e1_visionlora_seed3")]
    vision_siblings = [r for r in vision_siblings if r]
    outlier = audit_runs.get("full_e1_visionlora") or {}
    both = bool(outlier and len(vision_siblings) == 2)
    timing: dict[str, str | None] = {
        "langMinutesMin": num(min(r["minutes"] for r in language_runs), 0) if language_runs else None,
        "langMinutesMax": num(max(r["minutes"] for r in language_runs), 0) if language_runs else None,
        "langSecPerStepMin": num(min(r["seconds_per_step"] for r in language_runs), 2) if language_runs else None,
        "langSecPerStepMax": num(max(r["seconds_per_step"] for r in language_runs), 2) if language_runs else None,
        "visOutlierMinutes": num(outlier.get("minutes"), 0) if both else None,
        "visOutlierSecPerStep": num(outlier.get("seconds_per_step"), 2) if both else None,
        "visSiblingMinutesMin": num(min(r["minutes"] for r in vision_siblings), 0) if both else None,
        "visSiblingMinutesMax": num(max(r["minutes"] for r in vision_siblings), 0) if both else None,
        "visSiblingSecPerStepMin": num(min(r["seconds_per_step"] for r in vision_siblings), 2) if both else None,
        "visSiblingSecPerStepMax": num(max(r["seconds_per_step"] for r in vision_siblings), 2) if both else None,
        # Spoken as "more than N times faster", hence rounded down.
        "visOutlierSpeedup": str(int(min(r["seconds"] for r in vision_siblings) / outlier["seconds"])) if both else None,
        "visOutlierEpochLoss": num(outlier.get("train_loss_epoch"), 3) if both else None,
        "visSiblingEpochLossMin": num(min(r["train_loss_epoch"] for r in vision_siblings), 2) if both else None,
        "visSiblingEpochLossMax": num(max(r["train_loss_epoch"] for r in vision_siblings), 2) if both else None,
    }
    for name, value in timing.items():
        m.add(name, value)
    retime = audit_runs.get("full_e1_native_r8_retime")
    if retime:
        m.add("retimeMinutes", num(retime.get("minutes"), 0))
        m.add("retimePeakGB", num(retime.get("peak_allocated_gb"), 2))

    # ------------------------------------------------------------ v2 fix E
    yolo_tuned = load(Path("outputs/metrics/yolo26n_dfire_tuned_test.json"))
    yolo_sweep = load(Path("outputs/reports/yolo_threshold_sweep.json")) or {}
    tuned_cmp_v = Path("outputs/reports/comparison_full_e1_visionlora_vs_yolo26n_dfire_tuned_test.json")
    tuned_cmp_l = Path("outputs/reports/comparison_yolo26n_dfire_tuned_vs_full_e1_native_r8_test.json")
    tuned_ready = bool(yolo_tuned and "all" in yolo_tuned and tuned_cmp_v.is_file() and tuned_cmp_l.is_file())
    m.add("yoloTunedDone", "1" if tuned_ready else "0")
    if tuned_ready:
        block = yolo_tuned["all"]
        scene = block["scene_classification"]
        sci = block.get("scene_confidence_intervals_95", {})
        per = scene["per_class"]
        m.add("yoloTunedConf", num(yolo_tuned.get("confidence_threshold"), 2))
        m.add("yoloTunedAcc", num(scene["accuracy"]))
        m.add("yoloTunedAccCI", ci(sci.get("accuracy", {}).get("low"), sci.get("accuracy", {}).get("high")))
        m.add("yoloTunedMacroF", num(scene["macro_f1"]))
        m.add("yoloTunedMacroFCI", ci(sci.get("macro_f1", {}).get("low"), sci.get("macro_f1", {}).get("high")))
        m.add("yoloTunedFireRecall", num(block["fire_flag"]["recall"]))
        m.add("yoloTunedFireFPR", num(block["fire_flag"]["false_positive_rate"]))
        m.add("yoloTunedSmokeRecall", num(block["smoke_flag"]["recall"]))
        m.add("yoloTunedSmokeFPR", num(block["smoke_flag"]["false_positive_rate"]))
        m.add("yoloTunedFireOnlyRecall", num(per["fire_only"]["recall"]))
        loc = block.get("localization", {}).get("0.5", {})
        m.add("yoloTunedFireBoxP", num(loc.get("fire", {}).get("precision")))
        m.add("yoloTunedFireBoxR", num(loc.get("fire", {}).get("recall")))
        m.add("yoloTunedSmokeBoxP", num(loc.get("smoke", {}).get("precision")))
        m.add("yoloTunedSmokeBoxR", num(loc.get("smoke", {}).get("recall")))
        old = yolo_sweep.get("test_at_old") or {}
        m.add("yoloOldAcc", num(old.get("accuracy")))
        m.add("yoloOldMacroF", num(old.get("macro_f1")))
        paired("cyt", "comparison_full_e1_visionlora_vs_yolo26n_dfire_tuned_test.json")
        paired("ynt", "comparison_yolo26n_dfire_tuned_vs_full_e1_native_r8_test.json")

    # ------------------------------------------------------------ v2 fix F
    external = load(Path("outputs/reports/external_external.json"))
    m.add("externalDone", "1" if external else "0")
    if external:
        scene = external["scene_classification"]
        sci = external.get("scene_confidence_intervals_95", {})
        m.add("externalN", integer(external.get("n")))
        m.add("externalAcc", num(scene.get("accuracy")))
        m.add("externalAccCI", ci(sci.get("accuracy", {}).get("low"), sci.get("accuracy", {}).get("high")))
        m.add("externalMacroF", num(scene.get("macro_f1_present_labels", scene.get("macro_f1"))))
        m.add("externalMinDHash", integer(external.get("closest_dhash_to_dfire")))
        counts = external.get("label_counts", {})
        m.add("externalSmokeN", integer(counts.get("smoke_only", 0)))
        m.add("externalNeitherN", integer(counts.get("neither", 0)))
        m.add("externalSchemaRate", pct(external.get("schema_valid_rate")))
        m.add("externalFireRecall", num(external.get("fire_flag", {}).get("recall")))
        m.add("externalFireFPR", num(external.get("fire_flag", {}).get("false_positive_rate")))
        m.add("externalSmokeRecall", num(external.get("smoke_flag", {}).get("recall")))
        m.add("externalSmokeFPR", num(external.get("smoke_flag", {}).get("false_positive_rate")))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(m.lines) + "\n", encoding="utf-8")
    pending = sum(1 for line in m.lines if "\\pending" in line)
    print(f"wrote {OUT}: {len(m.lines) - 1} commands, {pending} still placeholders")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
