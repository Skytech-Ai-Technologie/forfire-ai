"""Train a YOLO detector on D-Fire with the same event-aware split as the VLM.

    python scripts/train_yolo.py --run-id yolo26n_dfire

Runs with the SYSTEM Python (ultralytics is installed there, not in the
Unsloth environment). Uses only files already on this machine.

The detector sees the same usable images as the VLM. A hard-linked copy of
the split is built once under data/yolo_view because Ultralytics expects
images and labels in parallel folders per split.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml  # noqa: E402

VIEW = Path("data/yolo_view")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the YOLO baseline on D-Fire.")
    parser.add_argument("--run-id", default="yolo26n_dfire")
    parser.add_argument("--config", default="configs/yolo.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--records-dir", default="data/processed")
    parser.add_argument("--rebuild-view", action="store_true", help="Recreate the hard-linked dataset view")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint if interrupted")
    return parser.parse_args(argv)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def dataset_root(data_config: str) -> Path:
    cfg = yaml.safe_load(Path(data_config).read_text(encoding="utf-8"))
    root = Path(cfg["dataset"]["root"])
    return root if root.is_absolute() else (Path(data_config).resolve().parent.parent / root).resolve()


def class_names(dataset_root_: Path) -> list[str]:
    names = yaml.safe_load((dataset_root_ / "dataset.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        return [names[key] for key in sorted(names)]
    return list(names)


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def build_view(root: Path, records_dir: Path, view: Path, rebuild: bool) -> None:
    """Hard-link the usable images and their label files into Ultralytics layout."""
    marker = view / "DONE"
    if marker.is_file() and not rebuild:
        return
    if rebuild and view.exists():
        shutil.rmtree(view)
    counts = {}
    for split in ("train", "val", "test"):
        records = read_jsonl(records_dir / {"train": "train.jsonl", "val": "validation.jsonl", "test": "test.jsonl"}[split])
        for record in records:
            image = root / record["image"]
            label = root / record["label"] if "label" in record else None
            if label is None:
                label = Path(str(image).replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")).with_suffix(".txt")
            link_or_copy(image, view / "images" / split / image.name)
            link_or_copy(label, view / "labels" / split / f"{image.stem}.txt")
        counts[split] = len(records)
    view.mkdir(parents=True, exist_ok=True)
    names = class_names(root)
    (view / "dfire.yaml").write_text(
        f"path: {view.resolve().as_posix()}\n"
        f"train: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {name}\n" for i, name in enumerate(names)), encoding="utf-8")
    marker.write_text(json.dumps(counts), encoding="utf-8")
    print(f"Dataset view built at {view}: {counts}", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    weights = Path(settings["weights"])
    if not weights.is_file():
        print(f"ERROR: starting weights not found: {weights}. This project trains offline; "
              "point 'weights' in configs/yolo.yaml at a model file already on this machine.", file=sys.stderr)
        return 2
    root = dataset_root(args.data_config)
    build_view(root, Path(args.records_dir), VIEW, args.rebuild_view)

    from ultralytics import YOLO

    # Ultralytics detection saves to runs/detect/outputs/yolo/<name>/
    run_dir = Path("runs/detect/outputs/yolo") / args.run_id
    record_path = run_dir / "baseline_record.json"
    if record_path.is_file():
        print(f"[skip] {args.run_id} already trained ({record_path})")
        return 0

    last = run_dir / "weights" / "last.pt"
    resumed = False
    started_at = time.time()

    # --- Resume path: pick up from the latest checkpoint ---
    if last.is_file() or args.resume:
        if not last.is_file():
            print(f"WARNING: --resume requested but {last} does not exist. "
                  "Training will start from scratch.", flush=True)
        else:
            resumed = True
            print(f"Resuming {args.run_id} from {last}", flush=True)
            # Also check for the Ultralytics results file (epoch tracking)
            results = run_dir / "results.csv"
            if results.is_file():
                print(f"  Found results.csv — Ultralytics will continue from last epoch.", flush=True)
            model = YOLO(str(last))
            model.train(
                data=str((VIEW / "dfire.yaml").resolve()), seed=int(settings["seed"]),
                epochs=int(settings["epochs"]), imgsz=int(settings["imgsz"]), batch=int(settings["batch"]),
                device=0, name=args.run_id, exist_ok=True,
                workers=int(settings.get("workers", 0)), patience=int(settings.get("patience", 30)),
                resume=True,  # Ultralytics will skip completed epochs
                pretrained=True, plots=False, verbose=True,
            )
            print(f"Resume training took {(time.time() - started_at) / 60:.1f} min", flush=True)

    # --- Fresh start ---
    else:
        model = YOLO(str(weights))
        model.train(
            data=str((VIEW / "dfire.yaml").resolve()), seed=int(settings["seed"]),
            epochs=int(settings["epochs"]), imgsz=int(settings["imgsz"]), batch=int(settings["batch"]),
            device=0, name=args.run_id, exist_ok=True,
            workers=int(settings.get("workers", 0)), patience=int(settings.get("patience", 30)),
            pretrained=True, plots=False, verbose=False,
        )
        print(f"Training took {(time.time() - started_at) / 60:.1f} min", flush=True)

    # --- Post-training validation ---
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        print("ERROR: training finished without a best.pt checkpoint", file=sys.stderr)
        return 1
    metrics = model.val(data=str((VIEW / "dfire.yaml").resolve()), split="test", plots=False, verbose=False)
    record = {
        "run_id": args.run_id, "weights": str(best), "config": settings,
        "note": "Ultralytics' own validation metrics on the test split; not comparable to VLM scene accuracy",
        "ultralytics_test_metrics": {
            "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
            "per_class_map50": [float(v) for v in metrics.box.maps],
        },
    }
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"YOLO baseline saved: {best}")
    print(f"mAP50 {record['ultralytics_test_metrics']['map50']:.4f}  mAP50-95 {record['ultralytics_test_metrics']['map50_95']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
