"""Run the base or fine-tuned model on one image and draw the parsed boxes.

    python scripts/run_inference.py --image path/to/image.jpg
    python scripts/run_inference.py --image path/to/image.jpg --adapter outputs/adapters/<run>

Run with the Python environment that has Unsloth installed. The output is an
AI prediction that requires human verification; it is not a confirmed emergency.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image, ImageDraw  # noqa: E402

from forfire.data.conversations import PROMPT  # noqa: E402
from forfire.inference.postprocess import parse_answer  # noqa: E402

COLORS = {"fire": (255, 90, 0), "smoke": (120, 150, 200)}
DISCLAIMER = "AI PREDICTION - REQUIRES HUMAN VERIFICATION"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-image fire/smoke inference.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--adapter", default="none", help="Adapter directory or 'none' for the base model")
    parser.add_argument("--model-config", default="configs/train_qwen3vl_2b.yaml")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output", help="Where to write the annotated image (default: outputs/inference/)")
    return parser.parse_args(argv)


def draw(image: Image.Image, parsed: dict) -> Image.Image:
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    if parsed["answer"] is not None:
        for obj in parsed["answer"].get("objects", []) if isinstance(parsed["answer"].get("objects"), list) else []:
            box = obj.get("bbox_xywh_normalized") if isinstance(obj, dict) else None
            if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
                continue
            x, y, w, h = box
            rect = [(x - w / 2) * image.width, (y - h / 2) * image.height,
                    (x + w / 2) * image.width, (y + h / 2) * image.height]
            color = COLORS.get(obj.get("class"), (255, 255, 255))
            draw.rectangle(rect, outline=color, width=max(2, image.width // 400))
            draw.text((rect[0] + 4, rect[1] + 4), str(obj.get("class")), fill=color)
    height = max(22, image.height // 30)
    draw.rectangle([0, 0, image.width, height], fill=(0, 0, 0))
    draw.text((6, height // 5), DISCLAIMER, fill=(255, 200, 0))
    return image


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"ERROR: image not found: {image_path}", file=sys.stderr)
        return 2
    import yaml

    from forfire.inference.predictor import load_predictor, predict

    model_config = yaml.safe_load(Path(args.model_config).read_text(encoding="utf-8"))
    adapter = None if args.adapter == "none" else args.adapter
    load_started = time.time()
    model, processor = load_predictor(model_config["model"], adapter)
    load_seconds = time.time() - load_started
    record = {"image": str(image_path.resolve()), "split": "user_image",
              "messages": [{"role": "user", "content": [
                  {"type": "image", "image": str(image_path.resolve())},
                  {"type": "text", "text": PROMPT},
              ]}]}
    # Warm up so the reported latency is not a one-off compilation time.
    predict(model, processor, record, Path("/"), max_new_tokens=8)
    result = predict(model, processor, record, Path("/"), max_new_tokens=args.max_new_tokens)

    print(f"Image           : {image_path}")
    print(f"Model           : {model_config['model']['name']}" + (f" + adapter {adapter}" if adapter else " (base, zero-shot)"))
    print(f"Load time       : {load_seconds:.1f} s")
    print(f"Latency         : {result['seconds']:.2f} s ({result['new_tokens']} new tokens)")
    print(f"JSON parsed     : {result['json_parsed']}")
    print(f"Schema valid    : {result['schema_valid']}")
    if result["errors"]:
        print(f"Problems        : {result['errors']}")
    print("Raw output      :")
    print(result["output_text"])
    print("Answer          :")
    print(json.dumps(result["answer"], indent=2))

    output_dir = Path(args.output or "outputs/inference")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_image = output_dir / f"{image_path.stem}_predicted.jpg"
    with Image.open(image_path) as source:
        draw(source, result).save(out_image, quality=90)
    (output_dir / f"{image_path.stem}_predicted.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nAnnotated image : {out_image}")
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
