"""Environment reporting and model loading through the installed Unsloth.

Unsloth is imported lazily so the data pipeline works in a Python environment
that does not have it.
"""
from __future__ import annotations

import importlib
import platform
import shutil
import sys
from pathlib import Path


def environment_report() -> dict:
    """Collect the package, GPU and disk facts needed to reproduce a run."""
    report: dict = {
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()}",
        "executable": sys.executable,
        "packages": {},
    }
    for name in ("unsloth", "unsloth_zoo", "torch", "transformers", "trl", "peft",
                 "bitsandbytes", "accelerate", "datasets", "PIL"):
        try:
            module = importlib.import_module(name)
            report["packages"][name] = getattr(module, "__version__", "unknown")
        except Exception as error:  # a missing optional package is reported, not fatal
            report["packages"][name] = f"NOT INSTALLED ({type(error).__name__})"

    try:
        import torch

        report["torch_cuda"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info()
            report["gpu"] = {
                "name": props.name,
                "total_vram_gb": round(total_b / 1e9, 2),
                "free_vram_gb_before_load": round(free_b / 1e9, 2),
            }
            report["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except Exception as error:
        report["torch_error"] = f"{type(error).__name__}: {error}"

    usage = shutil.disk_usage(Path.cwd().anchor)
    report["disk_free_gb_working_drive"] = round(usage.free / 1e9, 2)
    return report


def preflight_failures(report: dict) -> list[str]:
    """Return actionable problems that make training impossible."""
    problems = []
    for name in ("unsloth", "torch", "transformers", "trl", "peft"):
        if str(report["packages"].get(name, "")).startswith("NOT INSTALLED"):
            problems.append(
                f"{name} is not installed in {report['executable']}. Run the training "
                "scripts with the Python environment that has Unsloth."
            )
    if not report.get("cuda_available"):
        problems.append("CUDA is not available: a CUDA GPU with a matching torch build is required.")
    elif report.get("gpu", {}).get("free_vram_gb_before_load", 0.0) < 4.0:
        problems.append(
            f"Only {report['gpu']['free_vram_gb_before_load']} GB of GPU memory is free. "
            "The 4-bit model needs about 2.5 GB plus training overhead; "
            "close other programs using the GPU."
        )
    return problems


def load_model(model_config: dict):
    """Load a vision-language model with Unsloth and return ``(model, processor)``."""
    from unsloth import FastModel  # noqa: PLC0415  (import only where Unsloth is installed)

    dtype = model_config.get("dtype")
    model, processor = FastModel.from_pretrained(
        model_name=model_config["name"],
        max_seq_length=int(model_config["max_seq_length"]),
        dtype=None if dtype in (None, "auto") else dtype,
        load_in_4bit=bool(model_config.get("load_in_4bit", True)),
        load_in_8bit=False,
        full_finetuning=False,
        random_state=int(model_config.get("random_state", 3407)),
    )
    return model, processor


def add_lora(model, lora_config: dict, max_seq_length: int):
    """Attach a LoRA adapter with Unsloth's ``FastModel.get_peft_model``."""
    from unsloth import FastModel

    return FastModel.get_peft_model(
        model,
        r=int(lora_config["r"]),
        lora_alpha=int(lora_config["alpha"]),
        lora_dropout=float(lora_config["dropout"]),
        bias="none",
        finetune_vision_layers=bool(lora_config.get("finetune_vision_layers", False)),
        finetune_language_layers=bool(lora_config.get("finetune_language_layers", True)),
        finetune_attention_modules=bool(lora_config.get("finetune_attention_modules", True)),
        finetune_mlp_modules=bool(lora_config.get("finetune_mlp_modules", True)),
        use_gradient_checkpointing="unsloth",
        random_state=int(lora_config.get("random_state", 3407)),
        max_seq_length=max_seq_length,
    )


def trainable_parameters(model) -> dict:
    """Count trainable and total parameters of the attached adapters."""
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"trainable_parameters": trainable, "trainable_millions": round(trainable / 1e6, 2)}
