"""Box matching and localization metrics for the VLM's predicted boxes.

Predicted and ground-truth boxes are normalized centre-format
[x_center, y_center, width, height]. Predictions are matched to ground truth
by class and IoU with one-to-one greedy matching (highest IoU first).
"""
from __future__ import annotations

IOU_THRESHOLDS = (0.3, 0.5, 0.75)


def iou_xywh(a: list[float], b: list[float]) -> float:
    """Intersection over union of two normalized centre-format boxes."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_w * inter_h
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union > 0 else 0.0


def _valid_box(box) -> bool:
    return (
        isinstance(box, (list, tuple)) and len(box) == 4
        and all(isinstance(v, (int, float)) for v in box)
        and box[2] > 0 and box[3] > 0
    )


def match_detections(truth: list[dict], predicted: list[dict], iou_threshold: float) -> dict:
    """One-to-one matching of predicted objects to ground truth at one IoU threshold.

    ``truth``/``predicted`` are lists of ``{"class": ..., "bbox_xywh_normalized": [...]}``.
    Returns per-class and total true-positive, false-positive and false-negative
    counts and the IoU values of matched pairs.
    """
    candidates = []
    for p_index, p in enumerate(predicted):
        for t_index, t in enumerate(truth):
            if p.get("class") != t.get("class"):
                continue
            pb, tb = p.get("bbox_xywh_normalized"), t["bbox_xywh_normalized"]
            if not (_valid_box(pb) and _valid_box(tb)):
                continue
            value = iou_xywh(list(pb), list(tb))
            if value >= iou_threshold:
                candidates.append((value, p_index, t_index))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_p, used_t, matched_ious = set(), set(), []
    for value, p_index, t_index in candidates:
        if p_index in used_p or t_index in used_t:
            continue
        used_p.add(p_index)
        used_t.add(t_index)
        matched_ious.append(value)
    return {
        "tp": len(used_p),
        "fp": len(predicted) - len(used_p),
        "fn": len(truth) - len(used_t),
        "matched_ious": matched_ious,
    }


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def localization_metrics(truth: list[dict], predicted: list[dict]) -> dict:
    """Localization metrics for one image at several IoU thresholds, per class."""
    result: dict = {}
    for threshold in IOU_THRESHOLDS:
        entry: dict = {"all": _prf(**{k: v for k, v in match_detections(truth, predicted, threshold).items() if k != "matched_ious"})}
        for name in ("fire", "smoke"):
            t = [o for o in truth if o.get("class") == name]
            p = [o for o in predicted if o.get("class") == name]
            m = match_detections(t, p, threshold)
            entry[name] = _prf(m["tp"], m["fp"], m["fn"])
            entry[name]["matched_ious"] = m["matched_ious"]
        result[str(threshold)] = entry
    return result


def aggregate_localization(per_image: list[dict]) -> dict:
    """Pool per-image counts into dataset-level localization metrics.

    No average-precision is reported: predicted boxes carry no confidence
    score, so a ranked PR curve would be undefined.
    """
    summary: dict = {}
    for threshold in IOU_THRESHOLDS:
        entry: dict = {}
        for name in ("all", "fire", "smoke"):
            tp = sum(image[str(threshold)][name]["tp"] for image in per_image)
            fp = sum(image[str(threshold)][name]["fp"] for image in per_image)
            fn = sum(image[str(threshold)][name]["fn"] for image in per_image)
            ious = [v for image in per_image for v in image[str(threshold)].get(name, {}).get("matched_ious", [])]
            entry[name] = {**_prf(tp, fp, fn), "mean_iou_of_matched": sum(ious) / len(ious) if ious else None}
        summary[str(threshold)] = entry
    return summary


def boxes_in_range(answer: dict) -> tuple[int, int]:
    """Return ``(valid_boxes, invalid_boxes)`` of a predicted answer."""
    valid = invalid = 0
    for obj in answer.get("objects", []) if isinstance(answer.get("objects"), list) else []:
        box = obj.get("bbox_xywh_normalized") if isinstance(obj, dict) else None
        if _valid_box(box) and all(0 <= v <= 1 for v in box):
            valid += 1
        else:
            invalid += 1
    return valid, invalid
