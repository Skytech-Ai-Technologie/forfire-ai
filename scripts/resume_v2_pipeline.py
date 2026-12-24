"""Resumable, offline runner for the v2 reviewer-fix experiments.

    python scripts/resume_v2_pipeline.py --plan all
    python scripts/resume_v2_pipeline.py --plan seeds        # Fix B
    python scripts/resume_v2_pipeline.py --plan single       # Fix C
    python scripts/resume_v2_pipeline.py --plan timing       # Fix D
    python scripts/resume_v2_pipeline.py --plan yolo         # Fix E
    python scripts/resume_v2_pipeline.py --plan valid_only   # Fix A
    python scripts/resume_v2_pipeline.py --plan audit        # Fix F (audit sheets)
    python scripts/resume_v2_pipeline.py --plan report       # reports + paper rebuild
    python scripts/resume_v2_pipeline.py --plan all --status # show what is done

Every step checks for the file it produces and is skipped when that file
exists, so any plan can be repeated after sleep, restart or Ctrl+C. Training
steps pass --resume and continue from the latest checkpoint; evaluation steps
skip images already saved. Only one runner (old or v2) may run at a time; the
same lock file is used.

Offline: every subprocess runs with HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1
and HF_DATASETS_OFFLINE=1. Nothing is downloaded; the model comes from the
local cache and the dataset from disk.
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
O = ROOT / "outputs"
STATE = O / "pipeline_state_v2.json"
LOCK = O / "pipeline.lock"

UNSLOTH_PYTHON = Path(os.environ.get(
    "FORFIRE_PYTHON", r"python"))
PY311 = Path(os.environ.get(
    "FORFIRE_SYSTEM_PYTHON", r"python"))
SYSTEM_PYTHON = PY311 if PY311.is_file() else Path(sys.executable)

BATCHED = "configs/evaluation_batched.yaml"
SINGLE = "configs/evaluation.yaml"
VISION = "full_e1_visionlora"
VISION_B8 = f"{VISION}_b8"
LANG_B8 = "full_e1_native_r8_b8"


def _m(path: str) -> Path:
    return O / path


def eval_step(name: str, adapter: str, config: str, description: str) -> dict:
    return {
        "id": f"eval_{name}",
        "description": description,
        "done": [_m(f"metrics/{name}_test.json")],
        "command": ["scripts/evaluate_vlm.py", "--config", config, "--adapter", adapter, "--name", name],
        "python": "unsloth",
    }


def train_step(run_id: str, description: str, extra: list[str]) -> dict:
    return {
        "id": f"train_{run_id}",
        "description": description,
        "done": [_m(f"runs/{run_id}/experiment.json")],
        "command": ["scripts/train_vlm.py", "--train", "--resume", "--config", "configs/train_qwen3vl_2b.yaml",
                    "--run-id", run_id, *extra],
        "python": "unsloth",
    }


def compare(a: str, b: str, description: str) -> dict:
    return {
        "id": f"compare_{a}_vs_{b}",
        "description": description,
        "done": [_m(f"reports/comparison_{a}_vs_{b}_test.json")],
        "command": ["scripts/export_report.py", "--a", a, "--b", b, "--split", "test"],
        "python": "system",
    }


def system_step(step_id: str, description: str, command: list[str], done: list[Path], always: bool = False) -> dict:
    return {"id": step_id, "description": description, "done": [] if always else done,
            "command": command, "python": "system"}


# --------------------------------------------------------------------- Fix A
def valid_only_plan() -> list[dict]:
    return [system_step("valid_only", "Fix A: schema-valid vs overall accuracy for every saved prediction set",
                        ["scripts/analyze_valid_only.py"], [_m("reports/valid_only_comparison.json")], always=True)]


# --------------------------------------------------------------------- Fix B
def seeds_plan() -> list[dict]:
    s2, s3 = f"{VISION}_seed2", f"{VISION}_seed3"
    return [
        train_step(s2, "Fix B: repeat training of the vision+language model, seed 1234", ["--vision-lora", "--seed", "1234"]),
        eval_step(f"{s2}_b8", f"outputs/adapters/{s2}", BATCHED, "Batched evaluation of vision+language seed 1234"),
        compare(f"{s2}_b8", VISION_B8, "Paired comparison: vision+language seed 1234 vs seed 3407"),
        train_step(s3, "Fix B: repeat training of the vision+language model, seed 2025", ["--vision-lora", "--seed", "2025"]),
        eval_step(f"{s3}_b8", f"outputs/adapters/{s3}", BATCHED, "Batched evaluation of vision+language seed 2025"),
        compare(f"{s3}_b8", VISION_B8, "Paired comparison: vision+language seed 2025 vs seed 3407"),
        system_step("vision_seed_variance", "Fix B: summarise seed variance across the vision+language runs",
                    ["scripts/analyze_seed_variance.py"], [_m("reports/visionlora_seed_variance.json")], always=True),
    ]


# --------------------------------------------------------------------- Fix C
def single_plan() -> list[dict]:
    return [
        eval_step(VISION, f"outputs/adapters/{VISION}", SINGLE,
                  "Fix C: test-set evaluation of the headline model, one image at a time (same protocol as base)"),
        compare(VISION, "base", "Fix C: paired comparison, headline model vs base, both single-image protocol"),
        compare(VISION, VISION_B8, "Fix C: protocol check, same model single-image vs batched-8"),
    ]


# --------------------------------------------------------------------- Fix D
def timing_plan() -> list[dict]:
    retime = "full_e1_native_r8_retime"
    return [
        train_step(retime, "Fix D: repeat timing of the language-only training run (same settings and seed)", []),
        system_step("training_time_audit", "Fix D: audit wall-clock, steps, FLOPs and loss across all training runs",
                    ["scripts/analyze_training_time.py"], [_m("reports/training_time_audit.json")], always=True),
    ]


# --------------------------------------------------------------------- Fix E
def yolo_plan() -> list[dict]:
    tuned = "yolo26n_dfire_tuned"
    return [
        system_step("yolo_threshold_tune", "Fix E: tune the detector's scene confidence threshold on validation and evaluate test",
                    ["scripts/tune_yolo_threshold.py", "--run-id", "yolo26n_dfire", "--output-name", tuned],
                    [_m(f"metrics/{tuned}_test.json")]),
        compare(VISION_B8, tuned, "Fix E: paired comparison, vision+language batched vs tuned detector"),
        compare(tuned, LANG_B8, "Fix E: paired comparison, tuned detector vs language-only LoRA"),
    ]


# --------------------------------------------------------------------- Fix F
def audit_plan() -> list[dict]:
    return [system_step("audit_sheets", "Fix F: build annotation audit CSV and contact sheets for human review",
                        ["scripts/make_audit_sheet.py"], [Path("outputs/audit/audit_manifest.json")])]


# -------------------------------------------------------------------- report
def report_plan() -> list[dict]:
    return [system_step("build_v2_report_and_paper",
                        "Rebuild reports, paper numbers, figures, PDF and DOCX from all saved results",
                        ["scripts/build_paper.py"], [], always=True)]


PLANS = {
    "valid_only": valid_only_plan,
    "seeds": seeds_plan,
    "single": single_plan,
    "timing": timing_plan,
    "yolo": yolo_plan,
    "audit": audit_plan,
    "report": report_plan,
    "all": lambda: valid_only_plan() + seeds_plan() + single_plan() + timing_plan() + yolo_plan()
                   + audit_plan() + report_plan(),
}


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
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True).stdout or b""
        return str(pid).encode() in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable ForFire v2 experiment runner (offline).")
    parser.add_argument("--plan", choices=sorted(PLANS), default="all")
    parser.add_argument("--status", action="store_true", help="Only report what is done")
    args = parser.parse_args(argv)

    plan = PLANS[args.plan]()
    if args.status:
        state = load_state()["steps"]
        for step in plan:
            if not step["done"]:
                label = "always runs"
            else:
                done = all(p.is_file() for p in step["done"])
                label = "done" if done else state.get(step["id"], {}).get("status", "not started")
            print(f"[{label:<14}] {step['id']}: {step['description']}")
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
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                       HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true", TOKENIZERS_PARALLELISM="false")
            interpreter = SYSTEM_PYTHON if step.get("python") == "system" else UNSLOTH_PYTHON
            if not Path(interpreter).is_file():
                print(f"[fail] interpreter not found: {interpreter}", file=sys.stderr)
                state["steps"][step["id"]] = {"status": "failed (interpreter missing)"}
                save_state(state)
                return 2
            code = subprocess.call([str(interpreter), *step["command"]], cwd=str(ROOT), env=env)
            state["steps"][step["id"]] = {
                "status": "completed" if code == 0 else f"failed (exit {code})",
                "started": state["steps"][step["id"]]["started"],
                "seconds": round(time.time() - started),
            }
            save_state(state)
            if code != 0:
                print(f"[fail] {step['id']} exited with {code}. Fix the cause and re-run this file; "
                      "finished work is kept and an interrupted training/evaluation resumes where it stopped.",
                      file=sys.stderr)
                return code
            print(f"[done] {step['id']}", flush=True)
        print("All steps finished.", flush=True)
        return 0
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
