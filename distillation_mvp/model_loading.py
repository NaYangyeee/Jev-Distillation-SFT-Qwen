"""Shared single-GPU loading for text Qwen3 training and evaluation."""

import re
from pathlib import Path


def model_revision(model_path, revision, config):
    path = Path(model_path)
    snapshot = path.name if path.is_dir() and path.parent.name == "snapshots" else None
    resolved = getattr(config, "_commit_hash", None) or snapshot
    if resolved and revision and re.fullmatch(r"[0-9a-f]{40}", revision) and resolved != revision:
        raise ValueError(f"model snapshot {resolved} differs from requested revision {revision}")
    return resolved or revision


def check_text_qwen(config):
    if config.model_type != "qwen3":
        raise ValueError(f"requires text Qwen3, found {config.model_type}")
    if getattr(config, "quantization_config", None) is not None:
        raise ValueError("requires the original unquantized Qwen3 checkpoint")
    size = tuple(getattr(config, key, None) for key in (
        "hidden_size", "num_hidden_layers", "intermediate_size", "num_attention_heads", "num_key_value_heads",
    ))
    if size != (2560, 36, 9728, 32, 8):
        raise ValueError("Project 03 requires the Qwen3-4B text architecture")


def load_qwen(model_path, *, quantization="nf4", dtype="bf16", **load_options):
    import torch
    from transformers import AutoModelForCausalLM

    if quantization not in {"none", "nf4"} or dtype not in {"bf16", "fp16"}:
        raise ValueError("expected quantization none/nf4 and dtype bf16/fp16")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("an NVIDIA CUDA GPU is required")
    if dtype == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 is unavailable on the selected CUDA GPU")
    precision = torch.bfloat16 if dtype == "bf16" else torch.float16
    device = torch.cuda.current_device()
    if quantization == "nf4":
        from transformers import BitsAndBytesConfig

        return AutoModelForCausalLM.from_pretrained(
            model_path, **load_options, torch_dtype=precision, device_map={"": device},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=precision,
            ),
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_path, **load_options, torch_dtype=precision,
        low_cpu_mem_usage=True, use_safetensors=True,
    )
    if getattr(model, "is_quantized", False) or any(
        parameter.is_floating_point() and parameter.dtype != precision for parameter in model.parameters()
    ):
        raise RuntimeError(f"base weights did not load in unquantized {dtype}")
    return model.to(torch.device("cuda", device))
