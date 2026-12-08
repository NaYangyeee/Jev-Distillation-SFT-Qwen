"""Score E0-E3 on a frozen input set, with separate reference sources."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from train_qlora import END_OF_MESSAGE, load_4bit_qwen, render_generation_prompt

from .contract import LABELS, POLICY_VERSION, SYSTEM_PROMPT, input_fingerprint, load_jsonl, render_user
from .dataset import EVAL_SCOPE, SPECIAL_SCOPES, valid_teacher_prediction


EXPERIMENTS = ("E0", "E1", "E2", "E3")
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


def generate_rows(rows, model_path, revision, adapter):
    import torch
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    options = {"local_files_only": True, "revision": revision}
    config = AutoConfig.from_pretrained(model_path, **options)
    if config.model_type != "qwen3":
        raise ValueError("evaluation requires a text Qwen3 model")
    tokenizer = AutoTokenizer.from_pretrained(model_path, **options)
    model = load_4bit_qwen(model_path, **options)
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
            prompt = render_generation_prompt(row["messages"], tokenizer)
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
            generated = model.generate(**inputs, generation_config=generation)[0]
            generated = generated[inputs.input_ids.shape[-1]:].tolist()
            if generated and generated[-1] in stop_ids:
                generated.pop()
            predictions.append({
                "id": row["id"], "input_fingerprint": row["input_fingerprint"],
                "raw_output": tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False),
            })
    metadata = {"model_commit": getattr(config, "_commit_hash", None), "gpu": torch.cuda.get_device_name(),
                "max_new_tokens": MAX_NEW_TOKENS, "quantization": "nf4", "decoding": "greedy",
                "versions": {"torch": torch.__version__, **{
                    dependency: version(dependency) for dependency in ("transformers", "bitsandbytes", "tokenizers")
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
    for label in LABELS:
        support = sum(truth == label for truth, _ in pairs)
        predicted = sum(pred == label for _, pred in pairs)
        true_positive = sum(truth == pred == label for truth, pred in pairs)
        f1 = None
        if pairs:
            f1 = 2 * true_positive / (support + predicted) if support + predicted else 0.0
        per_label[label] = {"support": support, "predicted": predicted, "f1": f1}
    matched = len(pairs)
    return {
        "eligible": len(predictions), "matched": matched, "missing": len(predictions) - matched,
        "invalid_model_outputs_on_matched": sum(pred is None for _, pred in pairs),
        rate_name: sum(truth == pred for truth, pred in pairs) / matched if matched else None,
        "macro_f1": sum(item["f1"] for item in per_label.values()) / len(LABELS) if matched else None,
        "per_label": per_label,
    }


def evaluate(rows, predictions, ledger=(), gold=()):
    traces = matching_predictions(rows, predictions)
    ordinary = [row for row in rows if row["evaluation_scope"] == EVAL_SCOPE]
    by_id = {row["id"]: row["parsed_label"] for row in traces if row["evaluation_scope"] == EVAL_SCOPE}
    report = {
        "teacher_agreement": classification_metrics(by_id, live_references(ordinary, ledger), "agreement"),
        "independent_accuracy": classification_metrics(by_id, independent_references(ordinary, gold), "accuracy"),
        "diagnostic_slices": {},
    }
    diagnostics = {}
    for scope in SPECIAL_SCOPES:
        slice_rows = [row for row in traces if row["evaluation_scope"] == scope]
        diagnostics[scope] = slice_rows
        report["diagnostic_slices"][scope] = {
            "count": len(slice_rows),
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
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision")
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
            parser.error("E1-E3 require a local adapter with adapter_config.json and nonempty adapter weights")
    rows, digest = read_frozen(args.input, args.manifest)
    ledger = list(load_jsonl(args.teacher_ledger)) if args.teacher_ledger else []
    gold = list(load_jsonl(args.independent_gold)) if args.independent_gold else []
    if args.predictions:
        predictions = load_jsonl(args.predictions)
        metadata = {"prediction_source": "offline_predictions_file", "predictions_sha256": sha256(args.predictions)}
    else:
        predictions, metadata = generate_rows(rows, args.model, args.revision, args.adapter)
        metadata.update({"prediction_source": "model_generation", "model": args.model,
                         "revision": args.revision, "adapter": str(args.adapter) if args.adapter else None})
        if weights is not None:
            metadata["adapter_sha256"] = sha256(weights)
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
