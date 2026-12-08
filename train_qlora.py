"""Text Qwen3 SFT: response-only labels, inference-identical non-thinking prefix.

Run --validate-only against a local tokenizer before allocating GPU memory.
No data download, remote log export, deployment or service replacement is automatic.
"""
import argparse
import hashlib
import json
from pathlib import Path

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
                    if "messages" in row:
                        label_state = row.get("label_state")
                        source = row.get("teacher_source")
                        is_live = label_state == "teacher_pseudo" and source == "jev_live"
                        is_fixture = label_state == "teacher_fixture" and source in ("jev_mock", "jev_historical")
                        if not (is_live or (allow_fixture and is_fixture)):
                            raise ValueError("MVP training requires teacher_pseudo rows from jev_live")
                    values.append(tokenize_example(row, tokenizer, max_length))
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
    if not values:
        raise ValueError(f"empty dataset: {path}")
    return values


def load_4bit_qwen(model_path, **load_options):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this QLoRA configuration")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported; select a verified GPU/software stack")
    return AutoModelForCausalLM.from_pretrained(
        model_path, **load_options, torch_dtype=torch.bfloat16,
        device_map={"": torch.cuda.current_device()},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--revision", default=None)
    p.add_argument("--train", required=True)
    p.add_argument("--dev", required=True)
    p.add_argument("--output", default="checkpoints/qwen3-8b-intent")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--eval-steps", type=int, default=None, help="Evaluate every N optimizer steps instead of once per epoch.")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--gradient-accumulation", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261118)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--local-files-only", action="store_true")
    a = p.parse_args()
    if a.eval_steps is not None and a.eval_steps <= 0:
        p.error("--eval-steps must be positive")
    for dataset_path in (a.train, a.dev):
        if not Path(dataset_path).is_file():
            p.error(f"missing dataset file: {dataset_path}")
    from transformers import AutoConfig, AutoTokenizer
    load_options = {"local_files_only": a.local_files_only, "revision": a.revision}
    config = AutoConfig.from_pretrained(a.model, **load_options)
    if config.model_type != "qwen3":
        raise ValueError(f"requires text Qwen3, found {config.model_type}; VL weights are not interchangeable")
    tokenizer = AutoTokenizer.from_pretrained(a.model, **load_options)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    train = load_tokenized_dataset(a.train, tokenizer, a.max_length, allow_fixture=a.validate_only)
    dev = load_tokenized_dataset(a.dev, tokenizer, a.max_length, allow_fixture=a.validate_only)
    print(json.dumps({"train": len(train), "dev": len(dev),
                      "max_tokens": max(len(r['input_ids']) for r in train + dev),
                      "first_target": tokenizer.decode([x for x in train[0]['labels'] if x != -100]),
                      "thinking_enabled": False}, ensure_ascii=False), flush=True)
    if a.validate_only:
        return
    from importlib.metadata import version
    import platform
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments, set_seed
    set_seed(a.seed)
    model = load_4bit_qwen(a.model, **load_options)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=a.rank, lora_alpha=2*a.rank,
                                          lora_dropout=.05, target_modules=["q_proj", "v_proj"]))
    model.print_trainable_parameters()
    class Collator:
        def __call__(self, features):
            length = max(len(r["input_ids"]) for r in features)
            result = {}
            for key, pad in [("input_ids", tokenizer.pad_token_id), ("attention_mask", 0), ("labels", -100)]:
                result[key] = torch.tensor([r[key] + [pad]*(length-len(r[key])) for r in features], dtype=torch.long)
            return result
    args = TrainingArguments(output_dir=a.output, num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.gradient_accumulation, learning_rate=a.learning_rate,
        lr_scheduler_type="cosine", warmup_ratio=.03, weight_decay=.01,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit", logging_steps=10, save_strategy="epoch",
        eval_strategy="steps" if a.eval_steps else "epoch", eval_steps=a.eval_steps,
        prediction_loss_only=True, label_names=["labels"],
        save_total_limit=3, report_to="none", push_to_hub=False, seed=a.seed, data_seed=a.seed)
    trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_list(train),
                      eval_dataset=Dataset.from_list(dev), data_collator=Collator(), processing_class=tokenizer)
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"arguments": vars(a), "model_commit": getattr(config, "_commit_hash", None),
                "versions": {"python": platform.python_version(), "torch": torch.__version__, **{
                    dependency: version(dependency) for dependency in (
                        "transformers", "peft", "accelerate", "datasets", "bitsandbytes", "tokenizers",
                    )}},
                "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
                "data_sha256": {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                for name, path in [("train", a.train), ("dev", a.dev)]}}
    (output / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    result = trainer.train()
    trainer.save_state()
    trainer.save_metrics("train", result.metrics)
    trainer.save_model(a.output)
    tokenizer.save_pretrained(a.output)


if __name__ == "__main__":
    main()
