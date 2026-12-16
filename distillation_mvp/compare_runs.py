"""Compare generated E0/E1 or paired E1-control/E1-C predictions."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from .contract import LABELS, POLICY_VERSION, SYSTEM_PROMPT, load_jsonl
from .dataset import SPECIAL_SCOPES
from .training_runtime import read_json, sha256

PAIRED = ("E1-control", "E1-C")


EXACT_FIELDS = (
    "model_commit", "model_config_sha256", "tokenizer_sha256", "chat_template_sha256",
    "evaluation_sha256", "policy_version", "teacher_ledger_sha256",
    "quantization", "dtype", "base_dtypes", "decoding", "thinking_enabled",
    "max_new_tokens", "backend", "gpu",
)
OPTIONAL_MATCH_FIELDS = ("independent_gold_sha256", "system_prompt_sha256", "cuda_runtime")
DIGEST_FIELDS = (
    "model_config_sha256", "tokenizer_sha256", "chat_template_sha256",
    "evaluation_sha256", "teacher_ledger_sha256",
)


def _check_pair(runs, root):
    from .p3_dataset import E1, _align_e1, _check_partitions, verify_sft

    manifests, specs = [], []
    for arm, run in zip(PAIRED, runs):
        path = Path(root) / arm
        manifest = read_json(path / "manifest.json")
        spec = run["run_spec"]
        if (manifest["arm"] != arm or manifest["kind"] != "p3_sft" or manifest["compare_e1"] is not True
                or manifest["outputs"]["train.jsonl"]["rows"] != 999
                or not manifest["dev_version"] or manifest["policy_version"] != POLICY_VERSION
                or manifest["system_prompt_sha256"] != run["system_prompt_sha256"]
                or run["system_prompt_sha256"] != hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
                or manifest["frozen_eval_sha256"] != run["evaluation_sha256"]
                or manifest["e1_train_sha256"] != sha256(E1 / "train.jsonl")
                or spec["data_manifest_sha256"] != sha256(path / "manifest.json")
                or not re.fullmatch("[a-f0-9]{64}", run["run_manifest_sha256"])):
            raise ValueError(f"{arm} training manifest mismatch")
        for split in ("train", "dev"):
            name = f"{split}.jsonl"
            digest = sha256(path / name)
            if spec["data_sha256"][split] != digest or manifest["outputs"][name]["sha256"] != digest:
                raise ValueError(f"{arm} {split} digest mismatch")
        if arm == "E1-control" and spec["data_sha256"]["train"] != manifest["e1_train_sha256"]:
            raise ValueError("control must use original E1 train")
        for field in ("model_commit", "model_config_sha256", "chat_template_sha256", "tokenizer_sha256"):
            if spec[field] != run[field]:
                raise ValueError(f"{arm} training/evaluation mismatch: {field}")
        args = spec["arguments"]
        if (not isinstance(args.get("seed"), int) or args["quantization"] != run["quantization"]
                or args["dtype"] != run["dtype"] or not run["versions"].get("peft")):
            raise ValueError(f"{arm} training precision or seed missing")
        specs.append({k: v for k, v in spec.items() if k not in ("data_sha256", "data_manifest_sha256")})
        manifests.append(manifest)
    if specs[0] != specs[1]:
        raise ValueError("paired training configuration mismatch")
    for key in ("version", "dev_version"):
        if manifests[0][key] != manifests[1][key]:
            raise ValueError(f"paired {key} mismatch")
    if manifests[0]["outputs"]["dev.jsonl"] != manifests[1]["outputs"]["dev.jsonl"]:
        raise ValueError("paired dev mismatch")
    path = Path(root) / "E1-C"
    train, dev = (load_jsonl(path / name) for name in ("train.jsonl", "dev.jsonl"))
    for row in train + dev:
        verify_sft(row)
    if (len(dev) != manifests[1]["outputs"]["dev.jsonl"]["rows"]
            or {r["messages"][2]["content"] for r in dev} != set(LABELS)):
        raise ValueError("paired dev missing final labels")
    digest = _check_partitions([r["evidence"] for r in train], [r["evidence"] for r in dev])
    if digest != runs[0]["evaluation_sha256"] or _align_e1(train, digest)[1] != train:
        raise ValueError("paired frozen evaluation or original train order mismatch")


def check_comparable(e0, e1, *, paired_data=None):
    names = PAIRED if paired_data is not None else ("E0", "E1")
    for run, expected in zip((e0, e1), names):
        if run["experiment"] != expected or run["prediction_source"] != "model_generation":
            raise ValueError(f"{expected} requires its own model-generation metrics")
        if expected != "E0" and (not run["adapter"] or not re.fullmatch(r"[0-9a-f]{64}", run["adapter_sha256"])):
            raise ValueError(f"{expected} requires adapter and weights SHA-256")
    if paired_data is not None:
        _check_pair((e0, e1), paired_data)
    elif e0["adapter"] is not None or "adapter_sha256" in e0:
        raise ValueError("E0 must use the base model without an adapter")

    for field in EXACT_FIELDS:
        if e0[field] != e1[field] or e0[field] is None:
            raise ValueError(f"evaluation mismatch: {field}")
    for field in OPTIONAL_MATCH_FIELDS:
        if e0.get(field) != e1.get(field):
            raise ValueError(f"evaluation mismatch: {field}")
    for field in (*DIGEST_FIELDS, "independent_gold_sha256", "system_prompt_sha256"):
        if (field in DIGEST_FIELDS or field in e0) and not re.fullmatch(r"[0-9a-f]{64}", e0[field]):
            raise ValueError(f"invalid evaluation digest: {field}")
    if not re.fullmatch(r"[0-9a-f]{40}", e0["model_commit"]):
        raise ValueError("comparison requires a fixed model commit")
    if (e0["policy_version"] != POLICY_VERSION or e0["backend"] != "transformers"
            or e0["decoding"] != "greedy" or e0["thinking_enabled"] is not False
            or type(e0["max_new_tokens"]) is not int or e0["max_new_tokens"] <= 0):
        raise ValueError("comparison requires the frozen policy and non-thinking greedy Transformers evaluations")
    if (e0["quantization"] not in {"none", "nf4"} or e0["dtype"] not in {"bf16", "fp16"}
            or not e0["base_dtypes"]):
        raise ValueError("invalid model precision metadata")

    # PEFT is imported only when an adapter is loaded. Compare the shared runtime versions.
    packages = {"torch", "transformers", "tokenizers"}
    if e0["quantization"] == "nf4":
        packages.add("bitsandbytes")
    common = e0["versions"].keys() & e1["versions"].keys()
    if not packages <= common or not e1["versions"].get("peft"):
        raise ValueError("evaluation runtime version metadata is incomplete")
    for package in sorted(common):
        if not e0["versions"][package] or e0["versions"][package] != e1["versions"][package]:
            raise ValueError(f"runtime version mismatch: {package}")

    for section in ("teacher_agreement", "independent_accuracy"):
        before = e0[section]
        after = e1[section]
        for field in ("eligible", "matched", "missing"):
            if before[field] != after[field]:
                raise ValueError(f"reference count mismatch: {section}.{field}")
        for label in LABELS:
            if before["per_label"][label]["support"] != after["per_label"][label]["support"]:
                raise ValueError(f"reference support mismatch: {section}.{label}")
    if e0["teacher_agreement"]["matched"] <= 0:
        raise ValueError("teacher comparison requires matched JEV references")
    for run in (e0, e1):
        gold = run["independent_accuracy"]
        if gold["matched"] > 0 and not run.get("independent_gold_sha256"):
            raise ValueError("independent accuracy requires a gold reference SHA-256")
        if gold["matched"] == 0 and any(gold[key] is not None for key in ("accuracy", "macro_f1", "micro_f1")):
            raise ValueError("unmatched independent accuracy and F1 must be null")

    for before, after in (
        (e0["model_outputs"], e1["model_outputs"]),
        *((e0["diagnostic_slices"][scope], e1["diagnostic_slices"][scope]) for scope in SPECIAL_SCOPES),
    ):
        if before["count"] != after["count"]:
            raise ValueError("output sample count mismatch")


def percentage(value):
    return "null" if value is None else f"{value:.2%}"


def markdown_table(headers, rows):
    yield "| " + " | ".join(headers) + " |"
    yield "| " + " | ".join("---" for _ in headers) + " |"
    for row in rows:
        yield "| " + " | ".join(str(cell) for cell in row) + " |"
    yield ""


def classification_details(title, before, after, names):
    yield f"### {title}各类指标"
    yield ""
    yield from markdown_table(
        ("意图", "参考样本", *(f"{m} {arm}" for m in ("Precision", "Recall", "F1") for arm in names)),
        (
            (
                label, before["per_label"][label]["support"],
                *(percentage(run["per_label"][label][metric])
                  for metric in ("precision", "recall", "f1") for run in (before, after)),
            )
            for label in LABELS
        ),
    )
    for experiment, run in zip(names, (before, after)):
        yield f"### {experiment} {title}混淆矩阵"
        yield ""
        columns = (*LABELS, "invalid")
        yield from markdown_table(
            ("参考标签 / 模型输出", *columns),
            ((label, *(run["confusion_matrix"][label][col] for col in columns)) for label in LABELS),
        )


def output_rows(before, after):
    yield ("模型输出数", before["count"], after["count"])
    yield ("格式合规率", percentage(before["format_success_rate"]), percentage(after["format_success_rate"]))
    yield ("无效标签率", percentage(before["invalid_output_rate"]), percentage(after["invalid_output_rate"]))
    latencies = (before["latency"] or {}, after["latency"] or {})
    yield ("延迟样本数", *(values.get("samples", 0) for values in latencies))
    for name, key in (("平均延迟", "mean_s"), ("P50 延迟", "p50_s"), ("P95 延迟", "p95_s")):
        yield (f"{name}（ms）", *(f"{values[key] * 1000:.2f}" if key in values else "null" for values in latencies))


def render_report(e0, e1, sources, *, paired_data=None):
    check_comparable(e0, e1, paired_data=paired_data)
    names = (e0["experiment"], e1["experiment"])
    teacher = (e0["teacher_agreement"], e1["teacher_agreement"])
    gold = (e0["independent_accuracy"], e1["independent_accuracy"])
    lines = [
        f"# {'/'.join(names)} 冻结集对照", "",
        "教师一致率（teacher agreement）衡量学生模型与 JEV 教师标签的一致程度。"
        "独立准确率（independent accuracy）使用可匹配的独立人工金标。", "",
    ]
    lines += markdown_table(
        ("常规四分类", *names),
        [
            ("JEV 教师参考", *(run["matched"] for run in teacher)),
            ("教师一致率", *(percentage(run["agreement"]) for run in teacher)),
            ("教师参考 Macro-F1", *(percentage(run["macro_f1"]) for run in teacher)),
            ("教师参考 Micro-F1", *(percentage(run["micro_f1"]) for run in teacher)),
            ("独立人工参考", *(run["matched"] for run in gold)),
            ("独立准确率", *(percentage(run["accuracy"]) for run in gold)),
            ("独立参考 Macro-F1", *(percentage(run["macro_f1"]) for run in gold)),
            ("独立参考 Micro-F1", *(percentage(run["micro_f1"]) for run in gold)),
            *output_rows(e0["model_outputs"], e1["model_outputs"]),
        ],
    )
    lines += classification_details("教师参考", *teacher, names)
    if gold[0]["matched"]:
        lines += classification_details("独立人工参考", *gold, names)
    lines += ["## 澄清与高风险诊断", "", "这些切片报告四类标签及格式合规情况。", ""]
    for title, scope in (("澄清", "clarify"), ("高风险", "high_risk")):
        before, after = (run["diagnostic_slices"][scope] for run in (e0, e1))
        lines += [f"### {title}", ""]
        lines += markdown_table(
            ("观察项", *names),
            [
                *output_rows(before, after),
                *((label, before["model_output_counts"].get(label, 0), after["model_output_counts"].get(label, 0))
                  for label in (*LABELS, "outside_four_labels")),
            ],
        )

    lines += ["## 输入与运行条件", ""]
    lines += markdown_table(
        ("记录", "值"),
        [
            *((f"{experiment} metrics.json", f"`{path}`，SHA-256 `{digest}`") for experiment, path, digest in sources),
            *((field, f"`{e0[field]}`") for field in EXACT_FIELDS),
            *((field, f"`{e0[field]}`") for field in OPTIONAL_MATCH_FIELDS if field in e0),
            *((f"{run['experiment']} adapter SHA-256", run["adapter_sha256"]) for run in (e0, e1) if run["adapter"]),
            *((f"{run['experiment']} run manifest SHA-256", run["run_manifest_sha256"])
              for run in (e0, e1) if paired_data is not None),
            ("运行依赖版本", f"`{json.dumps(e1['versions'], sort_keys=True)}`"),
        ],
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e0", type=Path, help="E0 metrics.json")
    parser.add_argument("--e1", type=Path, help="E1 metrics.json")
    parser.add_argument("--control", type=Path, help="E1-control metrics.json")
    parser.add_argument("--e1-c", type=Path, help="E1-C metrics.json")
    parser.add_argument("--paired-data", type=Path, help="Directory containing both paired exports")
    parser.add_argument("--output", required=True, type=Path, help="Path to a new Markdown report")
    args = parser.parse_args()
    try:
        reports, sources = [], []
        if args.control and args.e1_c and args.paired_data and not (args.e0 or args.e1):
            pair = zip(PAIRED, (args.control, args.e1_c))
        elif args.e0 and args.e1 and not (args.control or args.e1_c or args.paired_data):
            pair = (("E0", args.e0), ("E1", args.e1))
        else:
            parser.error("use --e0 --e1 or --control --e1-c --paired-data")
        for experiment, source in pair:
            raw = source.read_bytes()
            reports.append(json.loads(raw))
            sources.append((experiment, source, hashlib.sha256(raw).hexdigest()))
        rendered = render_report(*reports, sources, paired_data=args.paired_data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            output.write(rendered)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(2, f"compare_runs: {error}\n")
    print(args.output)


if __name__ == "__main__":
    main()
