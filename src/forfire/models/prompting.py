"""Turn conversation records into model inputs with the model's own processor."""
from __future__ import annotations

from pathlib import Path

from PIL import Image


def resolve_image(record: dict, root: Path) -> Path:
    """Resolve a record's dataset-relative image path to an absolute file."""
    path = Path(record["image"])
    return path if path.is_absolute() else Path(root) / path


def runtime_messages(record: dict, root: Path, with_answer: bool = True) -> list[dict]:
    """Return chat messages whose image part carries an absolute path.

    Records store dataset-relative paths to stay portable; this processor only
    accepts an absolute path, URL or PIL image.
    """
    messages = []
    for message in record["messages"]:
        if message["role"] == "assistant" and not with_answer:
            continue
        content = [
            {"type": "image", "image": str(resolve_image(record, root))}
            if part.get("type") == "image" and isinstance(part.get("image"), (str, Path))
            else part
            for part in message["content"]
        ]
        messages.append({"role": message["role"], "content": content})
    return messages


def encode_prompt(processor, record: dict, root: Path, as_tensors: bool = True) -> dict:
    """Tokenize the user turn only, ready for generation."""
    return processor.apply_chat_template(
        runtime_messages(record, root, with_answer=False),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt" if as_tensors else None,
    )


def encode_training_example(processor, record: dict, root: Path, device=None) -> dict:
    """Tokenize prompt + answer and mask the prompt tokens in ``labels``.

    The loss is computed on the assistant answer only, including the tokens of
    the image the answer refers to.
    """
    full = processor.apply_chat_template(
        runtime_messages(record, root, with_answer=True),
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    prompt_length = int(encode_prompt(processor, record, root)["input_ids"].shape[1])
    labels = full["input_ids"].clone()
    labels[:, :prompt_length] = -100
    full["labels"] = labels
    if device is not None:
        full = full.to(device)
    return dict(full)


def _sequence_length(encoded: dict) -> int:
    """Length of the single sequence in a non-tensor encoding (a list holding one list)."""
    ids = encoded["input_ids"]
    if hasattr(ids, "shape"):
        return int(ids.shape[-1])
    return int(len(ids[0])) if len(ids) and hasattr(ids[0], "__len__") else int(len(ids))


def model_loss(model, inputs: dict):
    """Return ``(loss, logits)`` for a training-style forward call.

    Unsloth disables raw logits by default to save memory, so ``model(**inputs)``
    returns a scalar loss tensor; ``logits`` is then ``None``. With a standard
    model output object the loss and logits are taken from it.
    """
    import torch

    output = model(**inputs)
    if torch.is_tensor(output):
        if output.dim() != 0:
            raise TypeError(f"Expected a scalar loss from the model, got shape {tuple(output.shape)}")
        return output, None
    return output.loss, output.logits


def count_tokens(processor, record: dict, root: Path) -> dict:
    """Return prompt/total token counts and the visual-token count for one record."""
    prompt = encode_prompt(processor, record, root, as_tensors=False)
    total = processor.apply_chat_template(
        runtime_messages(record, root, with_answer=True),
        tokenize=True,
        return_dict=True,
        return_tensors=None,
    )
    grid = prompt.get("image_grid_thw")
    visual_tokens = None
    if grid is not None:
        # grid entries are (frames, patch rows, patch columns); a merge_size x merge_size
        # block of patches becomes one token. Accept [[f, h, w]] or [f, h, w].
        if hasattr(grid, "reshape"):          # tensor of shape (1, 3)
            grid = grid.reshape(-1).tolist()
        while hasattr(grid[0], "__len__"):    # nested lists such as [[1, 44, 80]]
            grid = list(grid[0])
        grid = [int(v) for v in grid]
        merge = int(getattr(processor.image_processor, "merge_size", 2))
        visual_tokens = grid[0] * grid[1] * grid[2] // (merge * merge)
    return {
        "image": record["image"],
        "split": record["split"],
        "image_pixels": Image.open(resolve_image(record, root)).size,
        "prompt_tokens": _sequence_length(prompt),
        "total_tokens": _sequence_length(total),
        "visual_tokens": visual_tokens,
    }


def load_image(record: dict, root: Path) -> Image.Image:
    """Open the record's image as RGB (RGBA sources are flattened to RGB)."""
    with Image.open(resolve_image(record, root)) as image:
        return image.convert("RGB")
