"""Resumable runner for the ForFire experiment sequence.

    python scripts/resume_pipeline.py                 # main plan: headline evaluation + comparison
    python scripts/resume_pipeline.py --plan ablations # extra training runs and their evaluations
    python scripts/resume_pipeline.py --plan yolo      # YOLO detector baseline
    python scripts/resume_pipeline.py --plan all       # everything, in order
    python scripts/resume_pipeline.py --status         # show what is done without running

Each step checks for the file it produces and is skipped when that file
exists, so a plan is safe to repeat after any interruption (sleep, restart,
Ctrl+C). Only one runner may execute at a time. Nothing is downloaded.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "outputs" / "pipeline_state.json"
LOCK = ROOT / "outputs" / "pipeline.lock"
O = ROOT / "outputs"

# The interpreter that has Unsloth; recorded so the runner does not depend on PATH.
UNSLOTH_PYTHON = Path(os.environ.get(
    "FORFIRE_PYTHON", r"python"))

MAIN_RUN = "full_e1_native_r8"
BATCHED = "configs/evaluation_batched.yaml"
EXACT = "configs/evaluation.yaml"


def _m(path: str) -> Path:
    return O / path


def eval_step(name: str, adapter: str, config: str, description: str, step_id: str | None = None) -> dict:
    return {
        "id": step_id or f"eval_{name}",
        "description": description,
        "done": [_m(f"metrics/{name}_test.json")],
        "command": ["scripts/evaluate_vlm.py", "--config", config, "--adapter", adapter, "--name", name],
    }


def train_step(run_id: str, description: str, extra: list[str]) -> dict:
    return {
        "id": f"train_{run_id}",
        "description": description,
        "done": [_m(f"runs/{run_id}/experiment.json")],
        # --resume continues from the latest checkpoint of an interrupted run
        "command": ["scripts/train_vlm.py", "--train", "--resume", "--config", "configs/train_qwen3vl_2b.yaml",
                    "--run-id", run_id, *extra],
    }


def compare(a: str, b: str, description: str, step_id: str | None = None) -> dict:
    return {
        "id": step_id or f"compare_{a}_vs_{b}",
        "description": description,
        "done": [_m(f"reports/comparison_{a}_vs_{b}_test.json")],
        "command": ["scripts/export_report.py", "--a", a, "--b", b, "--split", "test"],
        "python": "system",
    }


REPORT_STEP = {
    "id": "build_report",
    "description": "Rebuild tables, figures and the summary report from saved metrics",
    # always refreshed: it is fast and must reflect every finished step
    "done": [],
    "command": ["scripts/build_report.py"],
    "python": "system",
}

MAIN = "full_e1_native_r8"
SEED2 = "full_e1_native_r8_seed2"
R512 = "full_e1_r512"
LEAKY = "full_e1_foldersplit"
VISION = "full_e1_visionlora"


def main_plan(adapter_run: str = MAIN_RUN) -> list[dict]:
    """Headline result: fine-tuned vs base, one image at a time, paired comparison."""
    return [
        eval_step(adapter_run, f"outputs/adapters/{adapter_run}", EXACT,
                  f"Test-set evaluation of the fine-tuned model ({adapter_run}), one image at a time"),
        eval_step("base", "none", EXACT,
                  "Test-set evaluation of the base (zero-shot) model on the same records"),
        compare(adapter_run, "base", f"Paired statistical comparison: {adapter_run} vs base"),
        REPORT_STEP,
    ]


def ablation_plan() -> list[dict]:
    """Extra training runs, all evaluated with the same batched protocol."""
    main_b = f"{MAIN}_b8"
    steps: list[dict] = [
        eval_step(main_b, f"outputs/adapters/{MAIN}", BATCHED,
                  f"Batched-protocol evaluation of the main model ({MAIN})"),
        {
            "id": "decoding_stability",
            "description": "Measure repeatability and batch-vs-single sensitivity of decoding (300 images)",
            "done": [_m("reports/decoding_stability.json")],
            "command": ["scripts/check_decoding_stability.py", "--adapter", f"outputs/adapters/{MAIN}",
                        "--name", main_b, "--sample", "300"],
        },
        train_step(SEED2, "Repeat run: same settings, different random seed", ["--seed", "1234"]),
        eval_step(f"{SEED2}_b8", f"outputs/adapters/{SEED2}", BATCHED,
                  "Batched evaluation of the repeat-seed run"),
        compare(f"{SEED2}_b8", main_b, "Paired comparison: repeat seed vs main (training variability)"),
        train_step(R512, "Ablation: images shrunk to a 512-pixel budget during training",
                   ["--image-resize", "min"]),
        eval_step(f"{R512}_b8", f"outputs/adapters/{R512}", BATCHED,
                  "Batched evaluation of the 512-pixel run"),
        compare(f"{R512}_b8", main_b, "Paired comparison: 512-pixel vs native resolution"),
        train_step(LEAKY, "Experiment: training on the folder split (event leakage between splits)",
                   ["--data-dir", "data/processed_folder_split"]),
        eval_step(f"{LEAKY}_b8", f"outputs/adapters/{LEAKY}", BATCHED,
                  "Batched evaluation of the folder-split model on the event-aware test set"),
        {
            "id": "leak_inflation",
            "description": "Paired leak-inflation analysis (folder-split vs event-split training)",
            "done": [_m(f"reports/leak_inflation_{main_b}_vs_{LEAKY}_b8.json")],
            "command": ["scripts/analyze_leak_inflation.py", "--clean-model", main_b,
                        "--leaky-model", f"{LEAKY}_b8"],
            "python": "system",
        },
        train_step(VISION, "Ablation: vision tower adapted as well as the language model", ["--vision-lora"]),
        eval_step(f"{VISION}_b8", f"outputs/adapters/{VISION}", BATCHED,
                  "Batched evaluation of the vision+language LoRA run"),
        compare(f"{VISION}_b8", main_b, "Paired comparison: vision+language LoRA vs language-only LoRA"),
        REPORT_STEP,
    ]
    return steps


def yolo_plan() -> list[dict]:
    return [
        {
            "id": "train_yolo",
            "description": "Train the YOLO detector baseline on the event-aware split",
            "done": [Path("runs/detect/outputs/yolo/yolo26n_dfire/baseline_record.json")],
            "command": ["scripts/train_yolo.py", "--run-id", "yolo26n_dfire"],
            "python": "system",
        },
        {
            "id": "eval_yolo",
            "description": "Evaluate the YOLO baseline on the same test records as the VLM",
            "done": [_m("metrics/yolo26n_dfire_test.json")],
            "command": ["scripts/evaluate_yolo.py", "--run-id", "yolo26n_dfire"],
            "python": "system",
        },
        REPORT_STEP,
    ]


PLANS = {"main": lambda: main_plan(), "ablations": ablation_plan, "yolo": yolo_plan,
         "all": lambda: main_plan() + ablation_plan() + yolo_plan()}


def load_state() -> dict:
    if STATE.is_file() and STATE.stat().st_size > 0:
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            print(f"WARNING: {STATE} is corrupted; resetting state.", file=sys.stderr)
    return {"steps": {}}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _lock_is_live() -> bool:
    if not LOCK.is_file():
        return False
    try:
        pid = int(LOCK.read_text().strip() or 0)
    except ValueError:
        return False
    if os.name == "nt":
        # Read as bytes: the Windows output is in the system locale (this PC is
        # French), and decoding it as text raises on accented characters.
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True).stdout or b""
        return str(pid).encode() in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable ForFire experiment runner.")
    parser.add_argument("--plan", choices=sorted(PLANS), default="main")
    parser.add_argument("--status", action="store_true", help="Only report what is done")
    args = parser.parse_args(argv)

    plan = PLANS[args.plan]()
    if args.status:
        for step in plan:
            state = f"[{load_state()['steps'].get(step['id'], {}).get('status', 'not started')}]"
            print(f"{state:<18} {step['id']}: {step['description']}")
        return 0

    LOCK.parent.mkdir(parents=True, exist_ok=True)
    if _lock_is_live():
        print("Another runner is already executing; nothing to do.", file=sys.stderr)
        return 3
    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    state = load_state()
    try:
        for step in plan:
            if step["done"] and all(p.is_file() for p in step["done"]):
                print(f"[skip] {step['id']} already finished", flush=True)
                continue
            print(f"[run] {step['id']}: {step['description']}", flush=True)
            state["steps"][step["id"]] = {"status": "running", "started": datetime.now().isoformat(timespec="seconds")}
            save_state(state)
            started = time.time()
            env = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
            interpreter = sys.executable if step.get("python") == "system" else str(UNSLOTH_PYTHON)
            code = subprocess.call([interpreter, *step["command"]], cwd=str(ROOT), env=env)
            state["steps"][step["id"]] = {
                "status": "completed" if code == 0 else f"failed (exit {code})",
                "started": state["steps"][step["id"]]["started"],
                "seconds": round(time.time() - started),
            }
            save_state(state)
            if code != 0:
                print(f"[fail] {step['id']} exited with {code}. Fix the cause and re-run this script; "
                      "finished work is kept.", file=sys.stderr)
                return code
            print(f"[done] {step['id']}", flush=True)
        print("All steps finished.", flush=True)
        return 0
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
