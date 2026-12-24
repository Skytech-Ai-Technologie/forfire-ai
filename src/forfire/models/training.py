"""Training run assembly: record selection, trainer, batch verification, artifacts."""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ..data.conversations import SCENE_LABELS, extract_answer
from ..models.prompting import count_tokens, runtime_messages


def scene_of(record: dict) -> str:
    return extract_answer(record)["scene_label"]


def load_token_counts(path: Path) -> dict:
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def save_token_counts(counts: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(counts, handle)


def token_counts_for(records: list[dict], processor, root: Path, cache_path: Path) -> dict:
    """Return ``{image: token count info}``, computing and caching missing entries."""
    counts = load_token_counts(cache_path)
    missing = [record for record in records if record["image"] not in counts]
    if missing:
        for number, record in enumerate(missing, start=1):
            counts[record["image"]] = count_tokens(processor, record, root)
            if number % 500 == 0 or number == len(missing):
                print(f"  tokenized {number}/{len(missing)}", flush=True)
                save_token_counts(counts, cache_path)
    return counts


def select_records(
    records: list[dict],
    max_seq_length: int,
    counts: dict,
    seed: int,
    stratified_limit: int | None = None,
) -> tuple[list[dict], dict]:
    """Choose training records and report what was dropped and why.

    Records longer than ``max_seq_length`` are dropped rather than truncated,
    because truncation would cut the answer the model is trained to produce.
    A stratified limit takes equally many records per scene label without
    duplicating anything.
    """
    rng = random.Random(seed)
    kept = [r for r in records if counts.get(r["image"], {}).get("total_tokens", 0) <= max_seq_length]
    unmeasured = [r for r in records if r["image"] not in counts]
    dropped = [r for r in records if r["image"] in counts and r not in kept]
    info = {
        "input_records": len(records),
        "dropped_too_long": len(dropped),
        "unmeasured": len(unmeasured),
        "selection": "all",
    }
    if unmeasured:
        raise RuntimeError(f"{len(unmeasured)} records have no token count; run --token-stats first")
    if stratified_limit:
        by_scene: dict[str, list[dict]] = defaultdict(list)
        for record in kept:
            by_scene[scene_of(record)].append(record)
        for group in by_scene.values():
            group.sort(key=lambda r: r["image"])
            rng.shuffle(group)
        per_scene = stratified_limit // len(SCENE_LABELS)
        kept = [r for scene in SCENE_LABELS for r in by_scene[scene][:per_scene]]
        info["selection"] = f"stratified, up to {per_scene} per scene label"
    rng.shuffle(kept)
    info["selected_records"] = len(kept)
    info["scene_labels"] = dict(sorted(Counter(scene_of(r) for r in kept).items()))
    return kept, info


def runtime_dataset(records: list[dict], root: Path) -> list[dict]:
    """Records in the schema the trainer consumes: only ``messages``, absolute image paths."""
    return [{"messages": runtime_messages(record, root)} for record in records]


def build_trainer(model, processor, train_records: list[dict], run_dir: Path, settings: dict,
                  max_seq_length: int, eval_records: list[dict] | None = None):
    """Create the Unsloth trainer with the project's fixed training options."""
    from unsloth import UnslothTrainer, UnslothTrainingArguments, UnslothVisionDataCollator
    from unsloth import is_bfloat16_supported

    bf16 = is_bfloat16_supported()
    arguments = UnslothTrainingArguments(
        per_device_train_batch_size=int(settings["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(settings["gradient_accumulation_steps"]),
        warmup_ratio=float(settings.get("warmup_ratio", 0.03)),
        num_train_epochs=float(settings["num_train_epochs"]),
        max_steps=int(settings["max_steps"]) if settings.get("max_steps", -1) > 0 else -1,
        learning_rate=float(settings["learning_rate"]),
        lr_scheduler_type=settings.get("lr_scheduler_type", "linear"),
        weight_decay=float(settings.get("weight_decay", 0.0)),
        max_grad_norm=float(settings.get("max_grad_norm", 1.0)),
        logging_steps=int(settings["logging_steps"]),
        optim=settings.get("optim", "adamw_8bit"),
        fp16=not bf16,
        bf16=bf16,
        seed=int(settings["seed"]),
        data_seed=int(settings["seed"]),
        output_dir=str(run_dir / "checkpoints"),
        report_to="none",
        save_strategy=settings.get("save_strategy", "no"),
        save_steps=int(settings["save_steps"]) if int(settings.get("save_steps", 0)) > 0 else 500,
        save_total_limit=1,
        eval_strategy="no",
        dataloader_num_workers=int(settings.get("dataloader_num_workers", 0)),
        logging_first_step=True,
        remove_unused_columns=False,
    )
    # TRL refuses assistant_only_loss for vision models; Unsloth's vision
    # collator masks everything before the assistant answer instead. The marker
    # strings are read from the loaded processor's chat template, not hard-coded.
    from unsloth_zoo.dataset_utils import get_chat_template_parts, train_on_responses_only

    instruction_part, response_part = get_chat_template_parts(processor)
    # The collator default (resize="min") silently shrinks every image to a 512-pixel
    # budget. "max" keeps native resolution through the model's own processor.
    image_resize = settings.get("image_resize", "max")
    collator = UnslothVisionDataCollator(model, processor, resize=image_resize)
    collator.train_on_responses_only = train_on_responses_only(
        None, tokenizer=processor, return_function=True,
        instruction_part=instruction_part, response_part=response_part,
    )
    print(f"Response-only masking: instruction_part={instruction_part!r} response_part={response_part!r}",
          flush=True)
    print(f"Image resize: {image_resize!r}", flush=True)
    trainer = UnslothTrainer(
        model=model,
        processing_class=processor,
        train_dataset=train_records,
        eval_dataset=eval_records,
        data_collator=collator,
        max_seq_length=max_seq_length,
        args=arguments,
    )
    return trainer


def attach_batch_spy(trainer) -> list:
    """Capture every collated batch handed to the model (used for the first-batch check)."""
    batches: list = []
    original = trainer.data_collator

    def spy(features):
        batch = original(features)
        if len(batches) < 2:
            batches.append(batch)
        return batch

    trainer.data_collator = spy
    return batches


def verify_first_batch(batch, processor) -> dict:
    """Confirm a real image and a masked prompt reached the model.

    Raises ``RuntimeError`` when the image is missing: silently training on
    text alone would look like success and be meaningless.
    """
    import torch

    input_ids = batch["input_ids"]
    labels = batch["labels"]
    report: dict = {
        "batch_shape": list(input_ids.shape),
        "keys": sorted(k for k in batch.keys()),
    }
    pixels = batch.get("pixel_values")
    grid = batch.get("image_grid_thw")
    if pixels is None or pixels.numel() == 0 or grid is None:
        raise RuntimeError(f"No image reached the model: batch keys {report['keys']}")
    merge = int(getattr(processor.image_processor, "merge_size", 2))
    visual_tokens = int(grid.reshape(-1)[0] * grid.reshape(-1)[1] * grid.reshape(-1)[2]) // (merge * merge)
    report.update({
        "pixel_values_shape": list(pixels.shape),
        "image_grid": [int(v) for v in grid.reshape(-1).tolist()],
        "visual_tokens_expected": visual_tokens,
    })
    image_token_id = getattr(processor, "image_token_id", None)
    if image_token_id is None:
        for token in ("<|image_pad|>", "<|image|>", "<image>"):
            image_token_id = processor.tokenizer.convert_tokens_to_ids(token)
            if image_token_id != processor.tokenizer.unk_token_id:
                break
    if image_token_id is not None:
        report["image_token_id"] = int(image_token_id)
        report["image_tokens_in_input"] = int((input_ids[0] == image_token_id).sum())
    supervised = (labels[0] != -100).nonzero().flatten()
    report["supervised_tokens"] = int(supervised.numel())
    report["total_tokens"] = int(input_ids.shape[1])
    if supervised.numel() == 0:
        raise RuntimeError("No supervised tokens: the answer is not being trained on")
    first = int(supervised[0])
    report["first_supervised_position"] = first
    if image_token_id is not None:
        image_positions = (input_ids[0] == image_token_id).nonzero().flatten()
        if image_positions.numel() and first <= int(image_positions[-1]):
            raise RuntimeError("The loss covers image/prompt tokens: the prompt is not masked")
    text = processor.decode(input_ids[0][first:], skip_special_tokens=True)
    report["supervised_text_start"] = text[:120]
    if not text.lstrip().startswith("{"):
        raise RuntimeError(f"Supervised text does not start with the JSON answer: {text[:80]!r}")
    return report


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_record(**fields) -> dict:
    """Assemble the saved description of one run: config, data, results, environment."""
    manifest = Path("data/processed/manifest.json")
    record = {
        "run_id": fields["run_id"],
        "kind": fields["kind"],
        "created_utc": utc_now(),
        "status": "completed",
        "model": fields["config"]["model"]["name"],
        "lora": fields["lora"],
        "training": fields["settings"],
        "max_seq_length": fields["config"]["model"]["max_seq_length"],
        "adapter_path": str(fields["adapter_dir"]),
        "run_dir": str(fields["run_dir"]),
        "dataset": {
            "split_source": json.loads(Path("data/processed/vlm_data_summary.json").read_text(
                encoding="utf-8")).get("split_source"),
            "manifest_sha256": sha256_of_file(manifest) if manifest.is_file() else None,
            "selection": fields["selection"],
        },
        "result": {
            "optimizer_steps": fields["steps"],
            "examples_seen": fields["examples_seen"],
            "seconds": round(fields["seconds"], 1),
            "seconds_per_example": (round(fields["seconds"] / fields["examples_seen"], 4)
                                    if fields["examples_seen"] else None),
            "loss": fields["loss"],
            "gpu_memory": fields["memory"],
            "reload_inference": {k: v for k, v in fields["reload_inference"].items() if k != "answer"},
        },
        "first_batch": fields["batch_report"],
        "notes": fields["notes"],
        "environment": fields["environment"],
        "log_history": fields["log_history"],
    }
    return record


def registry_path() -> Path:
    return Path("outputs/experiments.json")


def update_registry(entry: dict) -> None:
    """Append or replace a run in ``outputs/experiments.json``."""
    path = registry_path()
    runs: list[dict] = []
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            runs = json.load(handle)
    runs = [run for run in runs if run.get("run_id") != entry["run_id"]] + [entry]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(runs, handle, indent=2)


def training_summary(log_history: list[dict]) -> dict:
    """Summarize the trainer's loss log (optimizer steps)."""
    losses = [(row["step"], row["loss"]) for row in log_history if "loss" in row]
    if not losses:
        return {}
    tail = [loss for _, loss in losses[len(losses) // 2:]]
    return {
        "logged_points": len(losses),
        "first_logged_loss": losses[0][1],
        "last_logged_loss": losses[-1][1],
        "median_second_half_loss": statistics.median(tail) if tail else None,
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id(kind: str) -> str:
    return f"{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
