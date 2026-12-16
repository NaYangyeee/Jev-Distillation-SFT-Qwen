"""Score E0-E3 on a frozen input set, with separate reference sources."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean, quantiles
from time import perf_counter

from train_qlora import END_OF_MESSAGE, render_generation_prompt

from .contract import LABELS, POLICY_VERSION, SYSTEM_PROMPT, input_fingerprint, load_jsonl, render_user
from .dataset import EVAL_SCOPE, SPECIAL_SCOPES, valid_teacher_prediction
from .model_loading import check_text_qwen, load_qwen, model_revision


EXPERIMENTS = ("E0", "E1", "E1+", "E1-control", "E1-C", "E2", "E3")
MAX_NEW_TOKENS = 12


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keyed(rows):
    result = {}
    for row in rows:
        sample_id = row["id"]
        if sample_id in result:
            raise ValueError(f"duplicate record ID: {sample_id}")
        result[sample_id] = row
    return result


def read_frozen(path, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = sha256(path)
    if digest != manifest["outputs"][path.name]["sha256"] or manifest["policy_version"] != POLICY_VERSION:
        raise ValueError("evaluation input or policy differs from the frozen manifest")
    rows = list(keyed(load_jsonl(path)).values())
    if sha256(path) != digest:
        raise ValueError("evaluation input changed while reading")
    if not rows:
        raise ValueError("frozen evaluation set is empty")
    for row in rows:
        messages = row["messages"]
        if (len(messages) != 2 or messages[0] != {"role": "system", "content": SYSTEM_PROMPT}
                or messages[1]["role"] != "user"):
            raise ValueError(f"{row['id']}: invalid evaluation messages")
        user = messages[1]["content"]
        payload = json.loads(user)
        if not isinstance(payload, dict) or set(payload) != {"user_input", "history", "context"}:
            raise ValueError(f"{row['id']}: unexpected evaluation user payload")
        payload["policy_version"] = row["policy_version"]
        if (row["policy_version"] != POLICY_VERSION or render_user(payload) != user
                or row["input_fingerprint"] != input_fingerprint(payload)):
            raise ValueError(f"{row['id']}: evaluation input fingerprint or contract mismatch")
        if row["evaluation_scope"] not in (EVAL_SCOPE, *SPECIAL_SCOPES):
            raise ValueError(f"{row['id']}: unknown evaluation scope")
    return rows, digest


def generate_rows(rows, model_path, revision, adapter, *, quantization="nf4", dtype="bf16"):
    import torch
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    options = {"local_files_only": True, "revision": revision}
    config = AutoConfig.from_pretrained(model_path, **options)
    check_text_qwen(config)
    resolved_revision = model_revision(model_path, revision, config)
    if quantization == "none" and not re.fullmatch(r"[0-9a-f]{40}", resolved_revision or ""):
        raise ValueError("nonquantized evaluation requires a fixed model commit hash or a Hugging Face snapshot path")
    if resolved_revision:
        options["revision"] = resolved_revision
    tokenizer = AutoTokenizer.from_pretrained(model_path, **options)
    config_sha256 = hashlib.sha256(config.to_json_string(use_diff=False).encode()).hexdigest()
    template_sha256 = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
    tokenizer_sha256 = hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
    if adapter is not None and (adapter / "run_manifest.json").is_file():
        receipt = json.loads((adapter / "run_manifest.json").read_text(encoding="utf-8"))
        expected = {"model_commit": resolved_revision, "quantization": quantization, "mixed_precision": dtype,
                    "chat_template_sha256": template_sha256, "tokenizer_sha256": tokenizer_sha256}
        for key, value in expected.items():
            if receipt.get(key) is not None and receipt[key] != value:
                raise ValueError(f"adapter training manifest has different {key}")
    model = load_qwen(model_path, quantization=quantization, dtype=dtype, **options)
    base_dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, local_files_only=True)
    model.eval()
    end_id = tokenizer.convert_tokens_to_ids(END_OF_MESSAGE)
    if end_id in {None, tokenizer.unk_token_id}:
        raise ValueError("Qwen end-of-message token missing")
    stop_ids = {end_id}
    if tokenizer.eos_token_id is not None:
        stop_ids.add(tokenizer.eos_token_id)
    generation = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS, do_sample=False, eos_token_id=sorted(stop_ids),
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else end_id,
    )
    predictions = []
    with torch.inference_mode():
        for row in rows:
            start = perf_counter()
            prompt = render_generation_prompt(row["messages"], tokenizer)
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
            generated = model.generate(**inputs, generation_config=generation)[0]
            generated = generated[inputs.input_ids.shape[-1]:].tolist()
            if generated and generated[-1] in stop_ids:
                generated.pop()
            raw_output = tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            predictions.append({
                "id": row["id"], "input_fingerprint": row["input_fingerprint"],
                "raw_output": raw_output, "latency_s": perf_counter() - start,
            })
    packages = ("transformers", "tokenizers", "bitsandbytes") if quantization == "nf4" else ("transformers", "tokenizers")
    metadata = {"model_commit": resolved_revision, "gpu": torch.cuda.get_device_name(), "backend": "transformers",
                "model_config_sha256": config_sha256, "chat_template_sha256": template_sha256,
                "tokenizer_sha256": tokenizer_sha256,
                "thinking_enabled": False, "max_new_tokens": MAX_NEW_TOKENS,
                "quantization": quantization, "dtype": dtype, "base_dtypes": base_dtypes, "decoding": "greedy",
                "versions": {"torch": torch.__version__, **{
                    dependency: version(dependency) for dependency in packages
                }}}
    if adapter is not None:
        metadata["versions"]["peft"] = version("peft")
    return predictions, metadata


def matching_predictions(rows, predictions):
    by_id = keyed(predictions)
    if by_id.keys() != {row["id"] for row in rows}:
        raise ValueError("predictions must cover every frozen ID exactly once")
    traces = []
    for row in rows:
        prediction = by_id[row["id"]]
        if prediction["input_fingerprint"] != row["input_fingerprint"] or not isinstance(prediction["raw_output"], str):
            raise ValueError(f"{row['id']}: prediction fingerprint or raw output mismatch")
        label = prediction["raw_output"].strip()
        traces.append({**prediction, "evaluation_scope": row["evaluation_scope"],
                       "parsed_label": label if label in LABELS else None})
    return traces


def live_references(rows, ledger):
    successful = defaultdict(set)
    for record in ledger:
        prediction = valid_teacher_prediction(record)
        if prediction is not None:
            successful[(record.get("id"), record.get("input_fingerprint"))].add(prediction)
    references = {}
    for row in rows:
        predictions = successful.get((row["id"], row["input_fingerprint"]), ())
        if len(predictions) == 1:
            references[row["id"]] = next(iter(predictions))
    return references


def independent_references(rows, gold):
    expected = keyed(rows)
    references = {}
    for sample_id, reference in keyed(gold).items():
        row = expected.get(sample_id)
        if (row is None or reference.get("input_fingerprint") != row["input_fingerprint"]
                or reference.get("policy_version") != row["policy_version"]
                or reference.get("label_state") != "human_approved"
                or reference.get("source") != "independent_human_gold"
                or not reference.get("review_batch_id") or reference.get("label") not in LABELS):
            raise ValueError(f"{sample_id}: invalid independent gold reference or provenance")
        references[sample_id] = reference["label"]
    return references


def classification_metrics(predictions, references, rate_name):
    pairs = [(truth, predictions[sample_id]) for sample_id, truth in references.items()]
    per_label = {}
    matrix = {truth: {label: 0 for label in (*LABELS, "invalid")} for truth in LABELS}
    for truth, pred in pairs:
        matrix[truth][pred if pred is not None else "invalid"] += 1
    for label in LABELS:
        support = sum(matrix[label].values())
        predicted = sum(values[label] for values in matrix.values())
        true_positive = matrix[label][label]
        per_label[label] = {
            "support": support, "predicted": predicted,
            "precision": (true_positive / predicted if predicted else 0.0) if pairs else None,
            "recall": (true_positive / support if support else 0.0) if pairs else None,
            "f1": (2 * true_positive / (support + predicted) if support + predicted else 0.0) if pairs else None,
        }
    matched = len(pairs)
    correct = sum(matrix[label][label] for label in LABELS)
    invalid = sum(values["invalid"] for values in matrix.values())
    return {
        "eligible": len(predictions), "matched": matched, "missing": len(predictions) - matched,
        "invalid_model_outputs_on_matched": invalid,
        rate_name: correct / matched if matched else None,
        "macro_f1": sum(item["f1"] for item in per_label.values()) / len(LABELS) if matched else None,
        "micro_f1": 2 * correct / (2 * matched - invalid) if matched else None,
        "confusion_matrix": matrix,
        "per_label": per_label,
    }


def output_metrics(traces):
    total = len(traces)
    invalid = sum(row["parsed_label"] is None for row in traces)
    latencies = [row["latency_s"] for row in traces if "latency_s" in row]
    latency = None
    if latencies:
        percentiles = quantiles(latencies, n=100, method="inclusive") if len(latencies) > 1 else latencies * 99
        latency = {"samples": len(latencies), "mean_s": mean(latencies),
                   "p50_s": percentiles[49], "p95_s": percentiles[94]}
    return {"count": total, "format_success_rate": (total - invalid) / total if total else None,
            "invalid_output_rate": invalid / total if total else None, "latency": latency}


def evaluate(rows, predictions, ledger=(), gold=()):
    traces = matching_predictions(rows, predictions)
    ordinary = [row for row in rows if row["evaluation_scope"] == EVAL_SCOPE]
    by_id = {row["id"]: row["parsed_label"] for row in traces if row["evaluation_scope"] == EVAL_SCOPE}
    report = {
        "teacher_agreement": classification_metrics(by_id, live_references(ordinary, ledger), "agreement"),
        "independent_accuracy": classification_metrics(by_id, independent_references(ordinary, gold), "accuracy"),
        "model_outputs": output_metrics([row for row in traces if row["evaluation_scope"] == EVAL_SCOPE]),
        "diagnostic_slices": {},
    }
    diagnostics = {}
    for scope in SPECIAL_SCOPES:
        slice_rows = [row for row in traces if row["evaluation_scope"] == scope]
        diagnostics[scope] = slice_rows
        report["diagnostic_slices"][scope] = {
            **output_metrics(slice_rows),
            "model_output_counts": dict(Counter(row["parsed_label"] or "outside_four_labels" for row in slice_rows)),
        }
    return report, traces, diagnostics


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def adapter_weights(path):
    if path is not None and (path / "adapter_config.json").is_file():
        for name in ("adapter_model.safetensors", "adapter_model.bin"):
            weights = path / name
            if weights.is_file() and weights.stat().st_size:
                return weights
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--teacher-ledger", type=Path)
    parser.add_argument("--independent-gold", type=Path)
    parser.add_argument("--predictions", type=Path, help="Score existing JSONL without loading model weights.")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--revision")
    parser.add_argument("--quantization", choices=("none", "nf4"), default="none")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("select a new --output-dir for this evaluation")
    weights = None
    if not args.predictions:
        if args.experiment == "E0" and args.adapter is not None:
            parser.error("E0 uses the base model")
        weights = adapter_weights(args.adapter)
        if args.experiment != "E0" and weights is None:
            parser.error("adapter evaluation requires adapter_config.json and nonempty adapter weights")
        if args.experiment in ("E1-control", "E1-C"):
            receipt = args.adapter / "run_manifest.json"
            if not receipt.is_file() or not args.teacher_ledger:
                parser.error("paired evaluation requires run_manifest.json and --teacher-ledger")
            training = receipt.read_bytes()
            weights_hash = sha256(weights)
    rows, digest = read_frozen(args.input, args.manifest)
    ledger = list(load_jsonl(args.teacher_ledger)) if args.teacher_ledger else []
    gold = list(load_jsonl(args.independent_gold)) if args.independent_gold else []
    if args.predictions:
        predictions = load_jsonl(args.predictions)
        metadata = {"prediction_source": "offline_predictions_file", "predictions_sha256": sha256(args.predictions)}
    else:
        predictions, metadata = generate_rows(
            rows, args.model, args.revision, args.adapter, quantization=args.quantization, dtype=args.dtype,
        )
        metadata.update({"prediction_source": "model_generation", "model": args.model,
                         "revision": args.revision, "adapter": str(args.adapter) if args.adapter else None})
        if weights is not None:
            metadata["adapter_sha256"] = sha256(weights)
        if args.experiment in ("E1-control", "E1-C"):
            if receipt.read_bytes() != training or weights_hash != metadata["adapter_sha256"]:
                raise ValueError("adapter changed during evaluation")
            metadata.update(run_spec=json.loads(training)["run_spec"],
                            run_manifest_sha256=hashlib.sha256(training).hexdigest(),
                            system_prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest())
    report, traces, diagnostics = evaluate(rows, predictions, ledger, gold)
    report.update({"experiment": args.experiment, "evaluation_sha256": digest,
                   "policy_version": POLICY_VERSION, **metadata})
    for name, path in (("teacher_ledger", args.teacher_ledger), ("independent_gold", args.independent_gold)):
        if path:
            report[f"{name}_sha256"] = sha256(path)
    args.output_dir.mkdir(parents=True)
    write_jsonl(args.output_dir / "predictions.jsonl", traces)
    for scope, slice_rows in diagnostics.items():
        write_jsonl(args.output_dir / f"{scope}.jsonl", slice_rows)
    rendered_report = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    (args.output_dir / "metrics.json").write_text(rendered_report, encoding="utf-8")
    print(rendered_report, end="")


if __name__ == "__main__":
    main()
