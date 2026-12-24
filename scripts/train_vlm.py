"""Preflight, token statistics and training entry point for the Qwen3-VL fine-tune.

    python scripts/train_vlm.py --preflight   --config configs/train_qwen3vl_2b.yaml
    python scripts/train_vlm.py --token-stats --config configs/train_qwen3vl_2b.yaml
    python scripts/train_vlm.py --pilot       --config configs/train_qwen3vl_2b.yaml
    python scripts/train_vlm.py --train       --config configs/train_qwen3vl_2b.yaml

Run this with the Python environment that has Unsloth installed.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml  # noqa: E402

from forfire.models.unsloth_loader import (  # noqa: E402
    add_lora,
    environment_report,
    load_model,
    preflight_failures,
    trainable_parameters,
)

SPLIT_FILES = {"train": "train.jsonl", "validation": "validation.jsonl", "test": "test.jsonl"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ForFire VLM preflight and training.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--preflight", action="store_true", help="Check compatibility and run real passes")
    parser.add_argument("--token-stats", action="store_true",
                        help="Tokenize every record and cache the lengths (no model load)")
    parser.add_argument("--pilot", action="store_true", help="Run a short stratified pilot training run")
    parser.add_argument("--train", action="store_true", help="Run full training on the whole training split")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted run of the same --run-id from its latest checkpoint")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--token-cache", default="data/processed/token_counts.json")
    parser.add_argument("--run-id", help="Name of the run (default: kind + timestamp)")
    parser.add_argument("--epochs", type=float, help="Override the number of training epochs")
    parser.add_argument("--max-steps", type=int, help="Override the number of optimizer steps")
    parser.add_argument("--vision-lora", action="store_true", help="Also adapt the vision tower (Experiment B)")
    parser.add_argument("--seed", type=int, help="Override the random seed (for repeat runs)")
    parser.add_argument("--image-resize", choices=["min", "max"],
                        help="Collator image policy: 'max' native resolution, 'min' 512-pixel budget")
    parser.add_argument("--data-dir", default="data/processed",
                        help="Folder holding train/validation/test records (for an alternative split)")
    parser.add_argument("--lora-r", type=int, help="Override the LoRA rank (alpha is set to 2 x rank)")
    parser.add_argument("--learning-rate", type=float, help="Override the learning rate")
    parser.add_argument("--notes", default="", help="Free-text note stored with the run")
    # preflight only
    parser.add_argument("--token-sample", type=int, help="Records used for the token-length survey")
    parser.add_argument("--output", default="outputs/reports/preflight.json")
    parser.add_argument("--adapter-dir", default="outputs/preflight/adapter")
    return parser.parse_args(argv)


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dataset_root(args: argparse.Namespace) -> Path:
    data_config = load_yaml(args.data_config)
    root = Path(data_config["dataset"]["root"])
    return root if root.is_absolute() else (Path(args.data_config).resolve().parent.parent / root).resolve()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return float("nan") if not ordered else ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def _gpu_gb(torch) -> dict:
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 3),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
    }


def run_preflight(args: argparse.Namespace):
    import torch

    config = load_yaml(args.config)
    report: dict = {"environment": environment_report(), "config": config}

    failures = preflight_failures(report["environment"])
    print("Environment")
    for key, value in report["environment"].items():
        if key != "packages":
            print(f"  {key}: {value}")
    for name, version in report["environment"]["packages"].items():
        print(f"  {name}: {version}")
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        report["failures"] = failures
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 2

    root = dataset_root(args)
    train_records = read_jsonl(Path("data/processed/train.jsonl"))
    held_out = read_jsonl(Path("data/processed/validation.jsonl"))

    print("\nLoading model")
    start = time.time()
    model, processor = load_model(config["model"])
    print(f"  loaded {config['model']['name']} in {time.time() - start:.1f} s; {_gpu_gb(torch)}")
    report["load_seconds"] = round(time.time() - start, 1)
    report["model_class"] = type(model).__name__
    report["processor_class"] = type(processor).__name__
    report["after_load"] = _gpu_gb(torch)

    max_seq = int(config["model"]["max_seq_length"])
    sample_size = args.token_sample or int(config.get("preflight", {}).get("token_sample_size", 300))
    rng = random.Random(config.get("training", {}).get("seed", 3407))
    survey = sorted(rng.sample(train_records, min(sample_size, len(train_records))), key=lambda r: r["image"])
    from forfire.models.prompting import count_tokens, encode_prompt, encode_training_example, model_loss

    print(f"\nToken-length survey on {len(survey)} training records")
    counts = [count_tokens(processor, record, root) for record in survey]
    prompts = [c["prompt_tokens"] for c in counts]
    totals = [c["total_tokens"] for c in counts]
    visuals = [c["visual_tokens"] for c in counts if c["visual_tokens"] is not None]
    report["token_survey"] = {
        "records": len(counts),
        "prompt_tokens": {k: percentile(prompts, f) for k, f in (("min", 0), ("median", 0.5), ("p95", 0.95), ("max", 1))},
        "total_tokens": {k: percentile(totals, f) for k, f in (("min", 0), ("median", 0.5), ("p95", 0.95), ("max", 1))},
        "visual_tokens": {k: percentile(visuals, f) for k, f in (("min", 0), ("median", 0.5), ("p95", 0.95), ("max", 1))},
        "fraction_over_max_seq_length": round(sum(t > max_seq for t in totals) / len(totals), 4),
        "max_seq_length": max_seq,
    }
    for name, values in (("prompt", prompts), ("total", totals), ("visual", visuals)):
        print(f"  {name:<6} tokens  min {min(values)}  median {statistics.median(values):.0f}  "
              f"p95 {percentile(values, 0.95):.0f}  max {max(values)}")
    print(f"  records longer than max_seq_length={max_seq}: "
          f"{report['token_survey']['fraction_over_max_seq_length']:.1%}")

    # A real multimodal forward pass on the training record closest to the median length.
    median_total = statistics.median(totals)
    length_of = {c["image"]: c["total_tokens"] for c in counts}
    example = min(survey, key=lambda r: abs(length_of[r["image"]] - median_total))
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    inputs = encode_training_example(processor, example, root, device=model.device)
    model.train()
    with torch.no_grad():
        forward_loss, logits = model_loss(model, inputs)
    report["forward_pass"] = {
        "image": example["image"], "input_tokens": int(inputs["input_ids"].shape[1]),
        "answer_tokens": int((inputs["labels"] != -100).sum()), "loss": float(forward_loss),
        "logits_returned": logits is not None,
        "seconds": round(time.time() - start, 3), **_gpu_gb(torch),
    }
    print(f"\nForward pass on {example['image']}")
    for key, value in report["forward_pass"].items():
        print(f"  {key}: {value}")

    # Several real optimizer steps; the first includes one-off compilation.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = add_lora(model, config["lora"], max_seq)
    report["lora"] = trainable_parameters(model)
    print(f"\nLoRA attached: {report['lora']}")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=float(config["training"]["learning_rate"])
    )
    model.train()
    by_image = {r["image"]: r for r in survey}
    step_examples = [example] + [by_image[i] for i in sorted(by_image)[:4]]
    steps = []
    for number, step_example in enumerate(step_examples, start=1):
        start = time.time()
        inputs = encode_training_example(processor, step_example, root, device=model.device)
        loss, _ = model_loss(model, inputs)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        steps.append({"step": number, "image": step_example["image"],
                      "input_tokens": int(inputs["input_ids"].shape[1]),
                      "loss": float(loss.detach()), "seconds": round(time.time() - start, 3)})
        print(f"Training step {number}: {steps[-1]}")
    steady = statistics.median(s["seconds"] for s in steps[1:]) if len(steps) > 1 else steps[0]["seconds"]
    report["training_steps"] = {
        "steps": steps,
        "first_step_seconds": steps[0]["seconds"],
        "steady_state_seconds_per_step": round(steady, 3),
        "images_per_second": round(1 / steady, 3),
        **_gpu_gb(torch),
    }
    print(f"Steady state: {steady:.2f} s per image step; {_gpu_gb(torch)}")

    # Save and reload the adapter.
    adapter_dir = Path(args.adapter_dir)
    model.save_pretrained(str(adapter_dir))
    reloaded, processor = load_model(config["model"])
    reloaded.load_adapter(str(adapter_dir), adapter_name="default")
    report["adapter"] = {
        "directory": str(adapter_dir),
        "size_mb": round(sum(p.stat().st_size for p in adapter_dir.rglob("*") if p.is_file()) / 1e6, 2),
        "reload_ok": True,
    }
    print(f"Adapter saved and reloaded: {report['adapter']}")

    # Inference on one held-out validation image.
    from forfire.inference.predictor import predict

    reloaded.eval()
    record = held_out[len(held_out) // 2]
    predict(reloaded, processor, record, root, max_new_tokens=16)   # warm up
    torch.cuda.reset_peak_memory_stats()
    result = predict(reloaded, processor, record, root, max_new_tokens=256)
    report["held_out_inference"] = {
        **{k: v for k, v in result.items() if k != "answer"},
        "output": result["output_text"][:1500],
        "ground_truth": record["messages"][1]["content"][0]["text"][:600],
        **_gpu_gb(torch),
    }
    print(f"\nHeld-out inference on {record['image']}: {result['new_tokens']} tokens in "
          f"{result['seconds']} s, peak {report['held_out_inference']['peak_allocated_gb']} GB")
    print(f"  output: {result['output_text'][:400]!r}")
    report["preflight_passed"] = True
    return report


def run_token_stats(args: argparse.Namespace) -> int:
    """Tokenize every record once; training runs use the cache to skip over-long examples."""
    from transformers import AutoProcessor

    from forfire.models.training import token_counts_for

    config = load_yaml(args.config)
    root = dataset_root(args)
    cache = Path(args.token_cache)
    processor = AutoProcessor.from_pretrained(config["model"]["name"])
    limit = int(config["model"]["max_seq_length"])
    for file_name in SPLIT_FILES.values():
        records = read_jsonl(Path("data/processed") / file_name)
        counts = token_counts_for(records, processor, root, cache)
        totals = [counts[r["image"]]["total_tokens"] for r in records]
        over = sum(t > limit for t in totals)
        print(f"{file_name}: {len(records)} records | total tokens median {statistics.median(totals):.0f} "
              f"max {max(totals)} | over {limit}: {over} ({over / len(totals):.2%})", flush=True)
    print(f"Token cache saved to {cache}")
    return 0


def run_training(args: argparse.Namespace, pilot: bool) -> int:
    import torch

    from forfire.inference.predictor import load_predictor, predict
    from forfire.models.training import (
        attach_batch_spy,
        build_trainer,
        new_run_id,
        run_record,
        runtime_dataset,
        select_records,
        token_counts_for,
        training_summary,
        update_registry,
        verify_first_batch,
    )

    config = load_yaml(args.config)
    root = dataset_root(args)
    run_id = args.run_id or new_run_id("pilot" if pilot else "full")
    run_dir = Path("outputs/runs") / run_id
    adapter_dir = Path("outputs/adapters") / run_id
    resume_checkpoint = None
    if run_dir.exists():
        saved = sorted((run_dir / "checkpoints").glob("checkpoint-*"),
                       key=lambda path: int(path.name.split("-")[-1]))
        if args.resume and saved:
            resume_checkpoint = str(saved[-1])
            print(f"Resuming from {resume_checkpoint}", flush=True)
        elif not args.resume:
            print(f"ERROR: run '{run_id}' already exists at {run_dir}. Pass --resume to continue it "
                  "from its latest checkpoint, or choose another --run-id.", file=sys.stderr)
            return 2
    run_dir.mkdir(parents=True, exist_ok=True)

    settings = dict(config["training"])
    settings["max_steps"] = int(config["pilot"]["max_steps"]) if pilot else -1
    if args.max_steps is not None:
        settings["max_steps"] = args.max_steps
    if args.epochs is not None:
        settings["num_train_epochs"] = args.epochs
    if args.learning_rate is not None:
        settings["learning_rate"] = args.learning_rate
    if args.seed is not None:
        settings["seed"] = args.seed
    if args.image_resize is not None:
        settings["image_resize"] = args.image_resize
    data_dir = Path(args.data_dir)
    lora = dict(config["lora"])
    if args.vision_lora:
        lora["finetune_vision_layers"] = True
    if args.lora_r is not None:
        lora["r"] = args.lora_r
        lora["alpha"] = 2 * args.lora_r
    lora["random_state"] = int(settings["seed"])
    max_seq = int(config["model"]["max_seq_length"])
    seed = int(settings["seed"])

    print(f"Run {run_id} ({'pilot' if pilot else 'full'})", flush=True)
    model, processor = load_model(config["model"])
    model = add_lora(model, lora, max_seq)

    train_records = read_jsonl(data_dir / "train.jsonl")
    counts = token_counts_for(train_records, processor, root, Path(args.token_cache))
    selected, selection = select_records(
        train_records, max_seq, counts, seed, int(config["pilot"]["subset_size"]) if pilot else None
    )
    selection["data_dir"] = str(data_dir)
    print(f"Training records: {selection}", flush=True)
    dataset = runtime_dataset(selected, root)

    started = time.time()
    # Record selection is seeded, so a resumed run rebuilds the same data order.
    trainer = build_trainer(model, processor, dataset, run_dir, settings, max_seq)
    batches = attach_batch_spy(trainer)
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    elapsed = time.time() - started
    if not batches:
        print("ERROR: no batch reached the model", file=sys.stderr)
        return 1
    batch_report = verify_first_batch(batches[0], processor)
    print(f"First batch verified: {batch_report}", flush=True)

    peak = _gpu_gb(torch)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    steps_done = int(trainer.state.global_step)
    examples_seen = steps_done * int(settings["gradient_accumulation_steps"])
    summary = training_summary(trainer.state.log_history)
    log_history = trainer.state.log_history

    # Reload from disk and run inference on a held-out validation image.
    del model, trainer
    torch.cuda.empty_cache()
    validation = read_jsonl(data_dir / "validation.jsonl")
    reloaded, processor = load_predictor(config["model"], adapter_dir)
    predict(reloaded, processor, validation[0], root, max_new_tokens=16)   # warm up
    result = predict(reloaded, processor, validation[len(validation) // 2], root, max_new_tokens=512)
    print(f"Reload inference on {result['image']}: json_parsed={result['json_parsed']} "
          f"schema_valid={result['schema_valid']} in {result['seconds']} s", flush=True)

    record = run_record(
        run_id=run_id, kind="pilot" if pilot else "full", config=config, settings=settings, lora=lora,
        selection=selection, steps=steps_done, examples_seen=examples_seen, seconds=elapsed, loss=summary,
        memory=peak, batch_report=batch_report, adapter_dir=adapter_dir, run_dir=run_dir,
        log_history=log_history, reload_inference=result, notes=args.notes, environment=environment_report(),
    )
    (run_dir / "log_history.json").write_text(json.dumps(record.pop("log_history"), indent=2), encoding="utf-8")
    (run_dir / "experiment.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    update_registry(record)
    print(f"\nDONE {run_id}: {steps_done} steps, {examples_seen} examples, {elapsed / 60:.1f} min, "
          f"peak {peak['peak_allocated_gb']} GB")
    print(f"Loss: {summary}")
    print(f"Adapter: {adapter_dir}")
    print(f"Record: {run_dir / 'experiment.json'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.token_stats:
        return run_token_stats(args)
    if args.preflight:
        report = run_preflight(args)
        if isinstance(report, int):
            return report
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nPREFLIGHT PASSED - report saved to {output}")
        return 0
    if args.pilot and args.train:
        print("Pass either --pilot or --train, not both.", file=sys.stderr)
        return 2
    if args.pilot or args.train:
        return run_training(args, pilot=args.pilot)
    print("Nothing to do: pass --preflight, --token-stats, --pilot or --train.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
