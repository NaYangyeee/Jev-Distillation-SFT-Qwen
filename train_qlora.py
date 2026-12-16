"""Text Qwen3 SFT: response-only labels, inference-identical non-thinking prefix.

Run --validate-only against a local tokenizer before allocating GPU memory.
No data download, remote log export, deployment or service replacement is automatic.
"""
import argparse
import hashlib
import json
import os
import re
from importlib.metadata import version
from pathlib import Path
from statistics import mean, quantiles

from distillation_mvp.model_loading import check_text_qwen, load_qwen, model_revision
from distillation_mvp.training_runtime import (
    sha256, training_evidence, validate_checkpoint, verify_data_manifest, write_json,
)

INTENT_LABELS = ("triage", "preconsult", "info", "other")
END_OF_MESSAGE = "<|im_end|>"


def render_generation_prompt(messages, tokenizer):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def tokenize_example(row, tokenizer, max_length):
    if "messages" in row:
        messages = row["messages"]
        if not isinstance(messages, list) or len(messages) != 3 or [
            message.get("role") if isinstance(message, dict) else None for message in messages
        ] != ["system", "user", "assistant"]:
            raise ValueError("expected MVP messages in system, user, assistant order")
        prompt_messages, completion = messages[:-1], messages[-1:]
    else:
        prompt_messages, completion = row["prompt"], row["completion"]
    prompt = render_generation_prompt(prompt_messages, tokenizer)
    if len(completion) != 1 or completion[0]["role"] != "assistant":
        raise ValueError("expected exactly one assistant completion")
    label = completion[0]["content"]
    if label not in INTENT_LABELS:
        raise ValueError("target must be one of four labels, without rationale")
    end_id = tokenizer.convert_tokens_to_ids(END_OF_MESSAGE)
    if end_id in {None, tokenizer.unk_token_id}:
        raise ValueError("Qwen end-of-message token missing")
    prefix_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + label + END_OF_MESSAGE, add_special_tokens=False)
    if full_ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("template prefix token boundary mismatch")
    if len(full_ids) > max_length:
        # Do not silently remove the latest user goal or the supervised label.
        raise ValueError(f"sequence length {len(full_ids)} exceeds {max_length}; shorten context or increase --max-length")
    target = full_ids[len(prefix_ids):]
    if len(target) < 2 or target[-1] != end_id:
        raise ValueError("expected label tokens followed by the Qwen end-of-message token")
    labels = [-100] * len(prefix_ids) + target
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def load_tokenized_dataset(path, tokenizer, max_length, *, allow_fixture=False):
    values = []
    with Path(path).open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if ("evidence" in row or "teachers" in row
                            or row.get("teacher_source") in ("p3_three_teacher", "p3_fixture")
                            or row.get("label_state") in ("teacher_consensus", "human_adjudicated")):
                        from distillation_mvp.p3_dataset import verify_sft

                        verify_sft(row, allow_fixture=allow_fixture)
                    elif "messages" in row:
                        label_state = row.get("label_state")
                        source = row.get("teacher_source")
                        is_live = label_state == "teacher_pseudo" and source == "jev_live"
                        # A human verdict on a divergent candidate keeps the JEV
                        # collection source but carries the human label, so it
                        # needs its own provenance before it may be trained on.
                        review = row.get("human_review") or {}
                        is_human = (label_state == "human_reviewed" and source == "jev_live"
                                    and bool(review.get("annotator")))
                        is_fixture = label_state == "teacher_fixture" and source in ("jev_mock", "jev_historical")
                        if not (is_live or is_human or (allow_fixture and is_fixture)):
                            raise ValueError(
                                "MVP training requires teacher_pseudo or human_reviewed rows from jev_live")
                    values.append(tokenize_example(row, tokenizer, max_length))
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
    if not values:
        raise ValueError(f"empty dataset: {path}")
    return values


def load_4bit_qwen(model_path, **load_options):
    return load_qwen(model_path, quantization="nf4", dtype="bf16", **load_options)


def pad_features(features, pad_token_id):
    length = max(len(row["input_ids"]) for row in features)
    return {
        key: [row[key] + [pad] * (length - len(row[key])) for row in features]
        for key, pad in (("input_ids", pad_token_id), ("attention_mask", 0), ("labels", -100))
    }


def tokenizer_report(paths, encoded, tokenizer, max_length):
    summary = {}
    for split, rows in encoded.items():
        lengths = [len(row["input_ids"]) for row in rows]
        percentiles = quantiles(lengths, n=100, method="inclusive") if len(lengths) > 1 else lengths * 99
        summary[split] = {
            "rows": len(rows), "min": min(lengths), "mean": mean(lengths), "p50": percentiles[49],
            "p95": percentiles[94], "p99": percentiles[98], "max": max(lengths),
            "over_limit": sum(length > max_length for length in lengths),
            "supervised_tokens": sum(label != -100 for row in rows for label in row["labels"]),
        }
    train = encoded["train"]
    first = train[0]
    with Path(paths["train"]).open(encoding="utf-8") as file:
        row = json.loads(next(line for line in file if line.strip()))
    messages = row["messages"][:-1] if "messages" in row else row["prompt"]
    prompt = render_generation_prompt(messages, tokenizer)
    if not prompt.endswith("<think>\n\n</think>\n\n"):
        raise ValueError("Qwen3 non-thinking generation prefix does not end with the empty thinking block")
    padded = pad_features([first, max(train, key=lambda item: len(item["input_ids"]))], tokenizer.pad_token_id)
    target_ids = [label for label in first["labels"] if label != -100]
    return {
        "splits": summary, "max_length": max_length,
        "thinking_enabled": False, "pad_token_id": tokenizer.pad_token_id,
        "transformers": version("transformers"), "tokenizers": version("tokenizers"),
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "example": {
            "source_jsonl": row, "prompt_messages": messages, "rendered_prompt": prompt,
            **first, "prefix_tokens": len(first["labels"]) - len(target_ids), "target_ids": target_ids,
            "decoded_target": tokenizer.decode(target_ids, clean_up_tokenization_spaces=False),
            "padded": {key: values[0] for key, values in padded.items()},
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--revision", default=None)
    p.add_argument("--quantization", default="none", choices=("none", "nf4"))
    p.add_argument("--dtype", default="bf16", choices=("bf16", "fp16"))
    p.add_argument("--train", required=True)
    p.add_argument("--dev", required=True)
    p.add_argument("--data-manifest", type=Path, help="Verify SHA-256 against a versioned SFT export.")
    p.add_argument("--output", default="checkpoints/qwen3-4b-intent")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--eval-steps", type=int, default=None, help="Evaluate every N optimizer steps instead of once per epoch.")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int)
    p.add_argument("--lora-dropout", type=float, default=.05)
    p.add_argument("--target-modules", nargs="+", default=["q_proj", "v_proj"])
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation", type=int, default=32)
    p.add_argument("--optimizer", choices=("adamw_torch", "paged_adamw_8bit"))
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--save-steps", type=int, help="Save every N optimizer steps instead of once per epoch.")
    p.add_argument("--resume-from-checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=20261118)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--tokenizer-report", type=Path, help="Write detailed tokenizer evidence from --validate-only.")
    p.add_argument("--local-files-only", action="store_true")
    a = p.parse_args()
    for name in ("max_length", "rank", "micro_batch_size", "gradient_accumulation", "eval_steps",
                 "logging_steps", "save_steps", "lora_alpha", "learning_rate", "epochs"):
        value = getattr(a, name)
        if value is not None and value <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if not 0 <= a.lora_dropout < 1 or a.max_steps == 0 or a.max_steps < -1:
        p.error("expected dropout in [0, 1) and --max-steps either -1 or positive")
    if a.tokenizer_report and not a.validate_only:
        p.error("--tokenizer-report requires --validate-only")
    if a.tokenizer_report and a.tokenizer_report.exists():
        p.error("select a new --tokenizer-report path")
    a.optimizer = a.optimizer or ("adamw_torch" if a.quantization == "none" else "paged_adamw_8bit")
    if a.quantization == "none" and a.optimizer != "adamw_torch":
        p.error("nonquantized LoRA uses adamw_torch")
    a.lora_alpha = a.lora_alpha or 2 * a.rank
    datasets = {"train": a.train, "dev": a.dev}
    for dataset_path in datasets.values():
        if not Path(dataset_path).is_file():
            p.error(f"missing dataset file: {dataset_path}")
    digests = {split: sha256(path) for split, path in datasets.items()}
    data_manifest = verify_data_manifest(a.data_manifest, datasets, digests) if a.data_manifest else None
    from transformers import AutoConfig, AutoTokenizer
    load_options = {"local_files_only": a.local_files_only, "revision": a.revision}
    config = AutoConfig.from_pretrained(a.model, **load_options)
    check_text_qwen(config)
    resolved_revision = model_revision(a.model, a.revision, config)
    if a.quantization == "none" and not re.fullmatch(r"[0-9a-f]{40}", resolved_revision or ""):
        p.error("nonquantized LoRA requires a fixed model commit hash or a Hugging Face snapshot path")
    if resolved_revision:
        load_options["revision"] = resolved_revision
    tokenizer = AutoTokenizer.from_pretrained(a.model, **load_options)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    encoded = {split: load_tokenized_dataset(path, tokenizer, a.max_length, allow_fixture=a.validate_only)
               for split, path in datasets.items()}
    if any(sha256(path) != digests[split] for split, path in datasets.items()):
        raise ValueError("training data changed during tokenization")
    train, dev = encoded["train"], encoded["dev"]
    print(json.dumps({"train": len(train), "dev": len(dev),
                      "max_tokens": max(len(r['input_ids']) for r in train + dev),
                      "first_target": tokenizer.decode([x for x in train[0]['labels'] if x != -100]),
                      "thinking_enabled": False}, ensure_ascii=False), flush=True)
    if a.validate_only:
        if a.tokenizer_report:
            report = tokenizer_report(datasets, encoded, tokenizer, a.max_length)
            report.update({"model_commit": resolved_revision, "data_sha256": digests,
                           "data_manifest_sha256": data_manifest})
            write_json(a.tokenizer_report, report)
        return
    import platform
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or torch.cuda.device_count() != 1:
        raise RuntimeError("select exactly one authorized GPU via CUDA_VISIBLE_DEVICES before starting")
    output = Path(a.output)
    packages = ["transformers", "peft", "accelerate", "datasets", "tokenizers",
                "safetensors", "huggingface_hub", "numpy", "jinja2"]
    if a.quantization == "nf4":
        packages.append("bitsandbytes")
    versions = {"python": platform.python_version(), "torch": torch.__version__,
                **{package: version(package) for package in packages}}
    excluded_arguments = {"output", "resume_from_checkpoint", "tokenizer_report", "data_manifest", "train", "dev"}
    arguments = {key: value for key, value in vars(a).items() if key not in excluded_arguments}
    source_root = Path(__file__).resolve().parent
    source_paths = ("train_qlora.py", "distillation_mvp/model_loading.py", "distillation_mvp/training_runtime.py")
    source_paths += ("distillation_mvp/p3_consensus.py", "distillation_mvp/p3_dataset.py",
                     "distillation_mvp/p3_providers.py", "distillation_mvp/contract.py")
    run_spec = {
        "arguments": arguments, "model_commit": resolved_revision,
        "model_config_sha256": hashlib.sha256(config.to_json_string(use_diff=False).encode()).hexdigest(),
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "data_sha256": digests, "data_manifest_sha256": data_manifest,
        "versions": versions, "cuda": torch.version.cuda,
        "effective_batch_size": a.micro_batch_size * a.gradient_accumulation,
        "source_sha256": {name: sha256(source_root / name) for name in source_paths},
    }
    checkpoint = validate_checkpoint(output, a.resume_from_checkpoint, run_spec) if a.resume_from_checkpoint else None
    if checkpoint is None:
        output.mkdir(parents=True)
    set_seed(a.seed)
    model = load_qwen(a.model, quantization=a.quantization, dtype=a.dtype, **load_options)
    if a.quantization == "none" and a.dtype == "bf16":
        probe = torch.ones((32, 32), device=model.device, dtype=torch.bfloat16)
        if (probe @ probe)[0, 0].item() != 32:
            raise RuntimeError("selected GPU failed a BF16 matrix multiplication")
    model.config.use_cache = False
    checkpointing_options = {"use_reentrant": False}
    if a.quantization == "nf4":
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=a.gradient_checkpointing,
                                               gradient_checkpointing_kwargs=checkpointing_options)
    base_parameters = tuple(model.parameters())
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=a.rank, lora_alpha=a.lora_alpha,
                                           lora_dropout=a.lora_dropout, target_modules=a.target_modules))
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if any(param.requires_grad for param in base_parameters) or not trainable or any(
        not (".lora_A." in name or ".lora_B." in name) for name, _ in trainable
    ):
        raise RuntimeError("expected frozen base weights and trainable LoRA A/B matrices only")
    tracked_parameter = next((name, param) for name, param in trainable if ".lora_B." in name)
    model.print_trainable_parameters()

    def collate(features):
        return {key: torch.tensor(values, dtype=torch.long)
                for key, values in pad_features(features, tokenizer.pad_token_id).items()}

    args = TrainingArguments(output_dir=a.output, num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.micro_batch_size, per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.gradient_accumulation, learning_rate=a.learning_rate,
        lr_scheduler_type="cosine", warmup_ratio=.03, weight_decay=.01,
        bf16=a.dtype == "bf16", fp16=a.dtype == "fp16", gradient_checkpointing=a.gradient_checkpointing,
        gradient_checkpointing_kwargs=checkpointing_options, optim=a.optimizer,
        logging_steps=a.logging_steps, logging_nan_inf_filter=False,
        save_strategy="steps" if a.save_steps else "epoch", save_steps=a.save_steps or 500,
        eval_strategy="steps" if a.eval_steps else "epoch", eval_steps=a.eval_steps,
        prediction_loss_only=True, label_names=["labels"], include_num_input_tokens_seen="non_padding",
        save_total_limit=3, report_to="none", push_to_hub=False, seed=a.seed, data_seed=a.seed)
    evidence = training_evidence(output, tracked_parameter, samples=len(train),
                                 tokens=sum(len(row["input_ids"]) for row in train), torch=torch, rank=a.rank)
    trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_list(train),
                      eval_dataset=Dataset.from_list(dev), data_collator=collate, processing_class=tokenizer,
                      callbacks=[evidence])
    if checkpoint is None:
        manifest = {**run_spec, "arguments": {**arguments, **datasets, "output": a.output},
                    "run_spec": run_spec, "data_paths": datasets,
                    "gpu": torch.cuda.get_device_name(), "gpu_compute_capability": torch.cuda.get_device_capability(),
                    "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                    "base_dtypes": sorted({str(param.dtype) for param in base_parameters}),
                    "adapter_dtypes": sorted({str(param.dtype) for _, param in trainable}),
                    "base_frozen": True, "optimizer": args.optim.value, "quantization": a.quantization,
                    "mixed_precision": a.dtype, "trainable_parameters": sum(param.numel() for _, param in trainable),
                    "base_parameters": sum(param.numel() for param in base_parameters)}
        write_json(output / "run_manifest.json", manifest)
        write_json(output / "training_arguments.json", args.to_dict())
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    if evidence.update is None or (a.max_steps > 0 and trainer.state.global_step != a.max_steps):
        raise RuntimeError("training ended without optimizer evidence or before the requested global step")
    final_eval = next((entry for entry in reversed(trainer.state.log_history)
                       if entry.get("step") == trainer.state.global_step and "eval_loss" in entry), None)
    trainer.save_metrics("eval", final_eval if final_eval is not None else trainer.evaluate())
    trainer.save_state()
    trainer.save_metrics("train", result.metrics)
    trainer.save_model(a.output)
    tokenizer.save_pretrained(a.output)


if __name__ == "__main__":
    main()
