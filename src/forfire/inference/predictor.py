"""Model loading and single-image inference for base and adapted models."""
from __future__ import annotations

import time
from pathlib import Path

import torch

from ..models.prompting import encode_prompt, runtime_messages
from .postprocess import parse_answer


def load_predictor(model_config: dict, adapter_dir: str | Path | None = None):
    """Load the base model, optionally with a saved LoRA adapter attached."""
    from ..models.unsloth_loader import load_model

    model, processor = load_model(model_config)
    if adapter_dir:
        adapter_dir = Path(adapter_dir)
        if not (adapter_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(f"No adapter found in {adapter_dir}")
        model.load_adapter(str(adapter_dir), adapter_name="default")
    model.eval()
    return model, processor


def predict(model, processor, record: dict, root: Path, max_new_tokens: int = 512) -> dict:
    """Run greedy inference on one record and parse the answer.

    The image file is read inside the timed section; preprocessing in the
    processor is included in the reported time, so latency here is an
    end-to-end single-image latency.
    """
    start = time.time()
    prompt = encode_prompt(processor, record, root).to(model.device)
    with torch.no_grad():
        output = model.generate(**prompt, max_new_tokens=max_new_tokens, do_sample=False)
    seconds = time.time() - start
    prompt_length = int(prompt["input_ids"].shape[1])
    text = processor.decode(output[0][prompt_length:], skip_special_tokens=True)
    return {
        "image": record["image"],
        "split": record.get("split"),
        "mode": "single",
        "output_text": text,
        "new_tokens": int(output.shape[1] - prompt_length),
        "prompt_tokens": prompt_length,
        "seconds": round(seconds, 3),
        **parse_answer(text),
    }


def predict_batch(model, processor, records: list[dict], root: Path, max_new_tokens: int = 512) -> list[dict]:
    """Run greedy inference on several records in one generate call.

    Prompts are left-padded so every sequence ends at the same position and
    the generated tokens of all rows start at the same index. Each row keeps
    its own image. ``seconds`` is the time for the whole batch, so latency
    figures must come from ``predict`` (``mode == "single"``), not from here.
    """
    messages = [runtime_messages(record, root, with_answer=False) for record in records]
    start = time.time()
    previous_side = getattr(processor, "padding_side", None)
    try:
        processor.padding_side = "left"
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    finally:
        if previous_side is not None:
            processor.padding_side = previous_side
    seconds = round(time.time() - start, 3)
    prompt_length = int(inputs["input_ids"].shape[1])
    results = []
    for index, record in enumerate(records):
        text = processor.tokenizer.decode(output[index][prompt_length:], skip_special_tokens=True)
        results.append({
            "image": record["image"],
            "split": record.get("split"),
            "mode": "batch",
            "output_text": text,
            "new_tokens": int(output.shape[1] - prompt_length),
            "prompt_tokens": prompt_length,
            "seconds": seconds,
            **parse_answer(text),
        })
    return results
