"""Save the YOLO baseline_record.json from the trained model."""
from ultralytics import YOLO
import json
import yaml
from pathlib import Path


def main():
    model = YOLO("runs/detect/outputs/yolo/yolo26n_dfire/weights/best.pt")
    metrics = model.val(data="data/yolo_view/dfire.yaml", split="test", plots=False, verbose=True)
    print(f"mAP50: {metrics.box.map50}")
    print(f"mAP50-95: {metrics.box.map}")
    print(f"Per class mAP50: {metrics.box.maps}")

    settings = yaml.safe_load(open("configs/yolo.yaml"))
    record = {
        "run_id": "yolo26n_dfire",
        "weights": "runs/detect/outputs/yolo/yolo26n_dfire/weights/best.pt",
        "config": settings,
        "note": "Ultralytics metrics on the test split; not comparable to VLM scene accuracy",
        "ultralytics_test_metrics": {
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "per_class_map50": [float(v) for v in metrics.box.maps],
        }
    }
    save_path = Path("runs/detect/outputs/yolo/yolo26n_dfire/baseline_record.json")
    with open(save_path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"Saved baseline_record.json to: {save_path}")


if __name__ == "__main__":
    main()
