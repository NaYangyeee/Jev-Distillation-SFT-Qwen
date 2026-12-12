"""File integrity and optimizer evidence for single-GPU training runs."""

import hashlib
import json
import math
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify_data_manifest(path, datasets, digests):
    from .contract import POLICY_VERSION

    before = sha256(path)
    manifest = read_json(path)
    if manifest["policy_version"] != POLICY_VERSION:
        raise ValueError("training data manifest policy does not match current policy")
    for split, dataset in datasets.items():
        receipt = manifest["outputs"][Path(dataset).name]
        if Path(dataset).name != f"{split}.jsonl" or receipt["sha256"] != digests[split]:
            raise ValueError(f"{split} does not match the supplied training data manifest")
    if before != sha256(path):
        raise ValueError("training data manifest changed while reading")
    return before


def validate_checkpoint(output, checkpoint, run_spec):
    manifest_path = output / "run_manifest.json"
    if not manifest_path.is_file() or read_json(manifest_path).get("run_spec") != run_spec:
        raise ValueError("cannot resume with changed model, data, environment or training configuration")
    checkpoint = Path(checkpoint).resolve()
    if checkpoint.parent != output.resolve() or not checkpoint.name.startswith("checkpoint-"):
        raise ValueError("resume requires a checkpoint-N directory inside the original output directory")
    required = ("adapter_config.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json")
    if any(not (checkpoint / name).is_file() or not (checkpoint / name).stat().st_size for name in required):
        raise ValueError("checkpoint is missing adapter configuration, optimizer, scheduler, RNG or Trainer state")
    if not any(p.is_file() and p.stat().st_size for p in (
        checkpoint / "adapter_model.safetensors", checkpoint / "adapter_model.bin",
    )):
        raise ValueError("checkpoint adapter weights are missing")
    adapter = read_json(checkpoint / "adapter_config.json")
    settings = run_spec["arguments"]
    if (adapter.get("r") != settings["rank"] or adapter.get("lora_alpha") != settings["lora_alpha"]
            or adapter.get("lora_dropout") != settings["lora_dropout"]
            or set(adapter.get("target_modules") or ()) != set(settings["target_modules"])):
        raise ValueError("checkpoint LoRA configuration differs from the run")
    try:
        step = int(checkpoint.name.removeprefix("checkpoint-"))
    except ValueError as error:
        raise ValueError("checkpoint name must identify the global step") from error
    state = read_json(checkpoint / "trainer_state.json")
    if step <= 0 or state["global_step"] != step:
        raise ValueError("checkpoint step does not match Trainer state")
    if step >= state["max_steps"]:
        raise ValueError("checkpoint has already reached the configured training step limit")
    if any(item.is_dir() and item.name.removeprefix("checkpoint-").isdigit()
           and int(item.name.removeprefix("checkpoint-")) > step for item in output.glob("checkpoint-*")):
        raise ValueError("resume from the latest checkpoint in this output directory")
    return checkpoint


def training_evidence(output, tracked_parameter, *, samples, tokens, torch, rank):
    from time import perf_counter
    from transformers import TrainerCallback

    name, parameter = tracked_parameter
    record_path = output / "training_events.jsonl"

    class EvidenceCallback(TrainerCallback):
        before = None
        update = None

        def on_train_begin(self, args, state, control, **kwargs):
            self.start = perf_counter()
            self.entry_step = state.global_step
            torch.cuda.reset_peak_memory_stats()

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            if self.update is not None:
                return
            # The first scheduled optimizer step can legitimately use zero LR during warmup.
            groups = kwargs["optimizer"].param_groups
            will_update = any(group["lr"] > 0 and any(p is parameter for p in group["params"]) for group in groups)
            if will_update:
                self.before = parameter.detach().clone()
                if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
                    raise RuntimeError(f"missing or nonfinite LoRA gradient for {name}")
                self.gradient_norm = parameter.grad.detach().float().norm().item()

        def on_optimizer_step(self, args, state, control, **kwargs):
            if self.before is not None:
                if getattr(kwargs["optimizer"], "step_was_skipped", False):
                    self.before = None
                    return
                change = (parameter.detach().float() - self.before.float()).abs().max().item()
                self.before = None
                self.update = {"parameter": name, "shape": list(parameter.shape), "rank": rank,
                               "requires_grad": parameter.requires_grad, "dtype": str(parameter.dtype),
                               "gradient_present": True, "gradient_norm": self.gradient_norm,
                               "max_abs_parameter_change": change, "global_step": state.global_step + 1}
                write_json(output / f"update-{state.global_step + 1:05d}.json", self.update)
                if not math.isfinite(change) or change == 0:
                    raise RuntimeError(f"no finite optimizer update observed for {name}")

        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            for key in ("loss", "train_loss", "eval_loss", "grad_norm"):
                if key in logs and not math.isfinite(logs[key]):
                    raise RuntimeError(f"nonfinite {key} at step {state.global_step}")
            elapsed = perf_counter() - self.start
            record = {**logs, "step": state.global_step, "epoch": state.epoch,
                      "elapsed_s": elapsed, "input_tokens_seen": state.num_input_tokens_seen,
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                      "tokenized_train_samples": samples, "tokenized_train_tokens_per_epoch": tokens,
                      "entry_step": self.entry_step}
            with record_path.open("a", encoding="utf-8") as output_file:
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    return EvidenceCallback()
