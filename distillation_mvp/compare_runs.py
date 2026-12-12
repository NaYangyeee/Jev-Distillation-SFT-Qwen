"""Compare generated E0/E1 predictions using their evaluation receipts."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from .contract import LABELS, POLICY_VERSION
from .dataset import SPECIAL_SCOPES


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


def check_comparable(e0, e1):
    for run, expected in ((e0, "E0"), (e1, "E1")):
        if run["experiment"] != expected or run["prediction_source"] != "model_generation":
            raise ValueError(f"{expected} requires its own model-generation metrics")
    if e0["adapter"] is not None or "adapter_sha256" in e0:
        raise ValueError("E0 must use the base model without an adapter")
    if not e1["adapter"] or not re.fullmatch(r"[0-9a-f]{64}", e1["adapter_sha256"]):
        raise ValueError("E1 must identify the loaded adapter and its weights SHA-256")

    for field in EXACT_FIELDS:
        if e0[field] != e1[field] or e0[field] is None:
            raise ValueError(f"E0/E1 evaluation mismatch: {field}")
    for field in OPTIONAL_MATCH_FIELDS:
        if e0.get(field) != e1.get(field):
            raise ValueError(f"E0/E1 evaluation mismatch: {field}")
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
            raise ValueError(f"E0/E1 runtime version mismatch: {package}")

    for section in ("teacher_agreement", "independent_accuracy"):
        before = e0[section]
        after = e1[section]
        for field in ("eligible", "matched", "missing"):
            if before[field] != after[field]:
                raise ValueError(f"E0/E1 reference count mismatch: {section}.{field}")
        for label in LABELS:
            if before["per_label"][label]["support"] != after["per_label"][label]["support"]:
                raise ValueError(f"E0/E1 reference support mismatch: {section}.{label}")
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
            raise ValueError("E0/E1 output sample count mismatch")


def percentage(value):
    return "null" if value is None else f"{value:.2%}"


def markdown_table(headers, rows):
    yield "| " + " | ".join(headers) + " |"
    yield "| " + " | ".join("---" for _ in headers) + " |"
    for row in rows:
        yield "| " + " | ".join(str(cell) for cell in row) + " |"
    yield ""


def classification_details(title, before, after):
    yield f"### {title}各类指标"
    yield ""
    yield from markdown_table(
        ("意图", "参考样本", "Precision E0", "Precision E1", "Recall E0", "Recall E1", "F1 E0", "F1 E1"),
        (
            (
                label, before["per_label"][label]["support"],
                *(percentage(run["per_label"][label][metric])
                  for metric in ("precision", "recall", "f1") for run in (before, after)),
            )
            for label in LABELS
        ),
    )
    for experiment, run in (("E0", before), ("E1", after)):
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


def render_report(e0, e1, sources):
    check_comparable(e0, e1)
    teacher = (e0["teacher_agreement"], e1["teacher_agreement"])
    gold = (e0["independent_accuracy"], e1["independent_accuracy"])
    lines = [
        "# E0/E1 冻结集对照", "",
        "教师一致率（teacher agreement）衡量学生模型与 JEV 教师标签的一致程度。"
        "独立准确率（independent accuracy）使用可匹配的独立人工金标。", "",
    ]
    lines += markdown_table(
        ("常规四分类", "E0", "E1"),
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
    lines += classification_details("教师参考", *teacher)
    if gold[0]["matched"]:
        lines += classification_details("独立人工参考", *gold)
    lines += ["## 澄清与高风险诊断", "", "这些切片报告四类标签及格式合规情况。", ""]
    for title, scope in (("澄清", "clarify"), ("高风险", "high_risk")):
        before, after = (run["diagnostic_slices"][scope] for run in (e0, e1))
        lines += [f"### {title}", ""]
        lines += markdown_table(
            ("观察项", "E0", "E1"),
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
            ("E1 adapter SHA-256", f"`{e1['adapter_sha256']}`"),
            ("运行依赖版本", f"`{json.dumps(e1['versions'], sort_keys=True)}`"),
        ],
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e0", required=True, type=Path, help="E0 metrics.json")
    parser.add_argument("--e1", required=True, type=Path, help="E1 metrics.json")
    parser.add_argument("--output", required=True, type=Path, help="Path to a new Markdown report")
    args = parser.parse_args()
    try:
        reports, sources = [], []
        for experiment, source in (("E0", args.e0), ("E1", args.e1)):
            raw = source.read_bytes()
            reports.append(json.loads(raw))
            sources.append((experiment, source, hashlib.sha256(raw).hexdigest()))
        rendered = render_report(*reports, sources)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            output.write(rendered)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(2, f"compare_runs: {error}\n")
    print(args.output)


if __name__ == "__main__":
    main()
