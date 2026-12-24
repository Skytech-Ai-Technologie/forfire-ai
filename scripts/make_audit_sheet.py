"""Fix F (part 1): build an offline annotation-audit sheet for human review.

    python scripts/make_audit_sheet.py

No network and no GPU. Two samples of the event-aware test split are drawn:

* 60 random test images (to estimate the annotation error rate as it is);
* 40 images where the final model was wrong while its output was schema-valid
  (to check whether the "error" is an annotation error or a model error).

For each sampled image the ground-truth annotation (scene label, flags, boxes)
and the model's prediction are written to a CSV with empty columns
``audit_verdict`` and ``audit_notes`` for a human to fill in. Contact sheets
with the boxes drawn (orange fire, blue smoke) are written as PNG files.

Outputs (in outputs/audit/):
  audit_template.csv, audit_manifest.json, sheet_XX.png
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("dfire")
OUT = Path("outputs/audit")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.is_file() else []


def main() -> int:
    parser = argparse.ArgumentParser(description="Build annotation audit sheets.")
    parser.add_argument("--predictions", default="outputs/predictions/full_e1_visionlora_b8_test.jsonl")
    parser.add_argument("--random", type=int, default=60)
    parser.add_argument("--errors", type=int, default=40)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--tile", type=int, default=240)
    args = parser.parse_args()

    records = {r["image"]: r for r in load_jsonl(Path("data/processed/test.jsonl"))}
    pred_path = Path(args.predictions)
    if not pred_path.is_file():
        # fall back to the single-image evaluation if the batched file is absent
        pred_path = Path("outputs/predictions/full_e1_visionlora_test.jsonl")
    preds = {r["image"]: r for r in load_jsonl(pred_path)}
    if not preds:
        print(f"ERROR: no predictions found at {args.predictions}", flush=True)
        return 2

    def truth_of(image: str) -> dict:
        content = records[image]["messages"][-1]["content"]
        text = content[0]["text"] if isinstance(content, list) else content
        return json.loads(text)

    rng = random.Random(args.seed)
    all_images = sorted(set(records) & set(preds))
    random_sample = rng.sample(all_images, min(args.random, len(all_images)))
    error_pool = []
    for image in all_images:
        row = preds[image]
        truth = truth_of(image)
        if row.get("schema_valid") and row["answer"]["scene_label"] != truth["scene_label"]:
            error_pool.append(image)
    error_sample = rng.sample(error_pool, min(args.errors, len(error_pool)))

    picked: list[tuple[str, str]] = [(img, "random") for img in random_sample] + [(img, "model_error") for img in error_sample]
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for image, selection in picked:
        truth = truth_of(image)
        pred = preds[image]
        pred_scene = pred["answer"]["scene_label"] if pred.get("schema_valid") else "invalid"
        rows.append({
            "image": image, "selection": selection,
            "gt_scene": truth["scene_label"], "gt_fire": truth["fire_detected"], "gt_smoke": truth["smoke_detected"],
            "gt_objects": json.dumps(truth["objects"]),
            "pred_scene": pred_scene, "pred_schema_valid": bool(pred.get("schema_valid")),
            "audit_verdict": "", "audit_notes": "",
        })
    with (OUT / "audit_template.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    cols, per_sheet = 5, 20
    tile = args.tile
    font = ImageFont.load_default()
    sheets = []
    for start in range(0, len(rows), per_sheet):
        chunk = rows[start:start + per_sheet]
        sheet = Image.new("RGB", (cols * tile, ((len(chunk) + cols - 1) // cols) * (tile + 34)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(chunk):
            cx, cy = (index % cols) * tile, (index // cols) * (tile + 34)
            try:
                with Image.open(ROOT / row["image"]) as source:
                    image = source.convert("RGB")
                    image.thumbnail((tile - 4, tile - 4))
                    sheet.paste(image, (cx + 2, cy + 2))
            except Exception:
                draw.text((cx + 4, cy + 4), "missing image", fill="red", font=font)
            truth_objects = json.loads(row["gt_objects"])
            for obj in truth_objects:
                box = obj.get("bbox_xywh_normalized")
                if not (isinstance(box, list) and len(box) == 4):
                    continue
                x, y, w, h = box
                color = "#e8732a" if obj.get("class") == "fire" else "#5b8def"
                draw.rectangle([cx + 2 + (x - w / 2) * (tile - 4), cy + 2 + (y - h / 2) * (tile - 4),
                                cx + 2 + (x + w / 2) * (tile - 4), cy + 2 + (y + h / 2) * (tile - 4)], outline=color, width=2)
            caption = f"{Path(row['image']).name} [{row['selection'][:3]}] GT:{row['gt_scene']} PR:{row['pred_scene']}"
            draw.text((cx + 3, cy + tile + 2), caption[:40], fill="black", font=font)
            draw.text((cx + 3, cy + tile + 16), caption[40:80], fill="black", font=font)
        name = f"sheet_{start // per_sheet + 1:02d}.png"
        sheet.save(OUT / name)
        sheets.append(name)

    manifest = {
        "seed": args.seed, "predictions_used": str(pred_path),
        "random_sample": len(random_sample), "error_sample": len(error_sample),
        "error_pool": len(error_pool), "total": len(rows),
        "csv": str(OUT / "audit_template.csv"), "sheets": sheets,
        "note": "fill audit_verdict (correct / annotation_error / model_error) and audit_notes in the CSV; "
                "boxes drawn are the ground-truth annotation boxes (orange fire, blue smoke)",
    }
    (OUT / "audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} audit rows ({len(random_sample)} random, {len(error_sample)} model errors) to {OUT}")
    print(f"sheets: {', '.join(sheets)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
