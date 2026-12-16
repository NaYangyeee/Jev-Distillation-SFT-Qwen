"""Print-only 4B experiment plan and offline, immutable Dev-v2 packaging."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from .contract import LABELS, POLICY_VERSION, input_fingerprint
from .dataset import _publish
from .p3_consensus import evidence_sha256
from .p3_dataset import _sft, verify_sft
from .p3_guard import (
    MODELS, ROOT, Reserved, check_dialogue, check_pins, exclusions, normalized_hash, scenario_hash,
    strict_json, strict_rows, train_pool,
)
from .training_runtime import sha256, validate_checkpoint

CONFIG = ROOT / "configs/project03_4b.json"
MATRIX = ROOT / "reports/project03_20261215/dev_v2_scenario_matrix.json"
RUN = Path("distillation_mvp/runs/project-03/comparison-v2")
DEV = {"partition": "dev-v2", "per_final_label": 25, "variants_per_family": 1}


def read(path):
    return strict_json(path.read_text(encoding="utf-8"))


def load_config():
    check_pins()
    cfg = read(CONFIG)
    if (cfg["policy_version"] != POLICY_VERSION or cfg["model"] != "Qwen/Qwen3-4B"
            or cfg["quantization"] != "none" or cfg["dtype"] != "bf16"
            or not re.fullmatch("[a-f0-9]{40}", cfg["revision"]) or cfg["dev"] != DEV
            or cfg["arms"] != {"E0": None, "E1": "data/E1/train.jsonl", "E1+": "data/E1plus/train.jsonl"}):
        raise ValueError("unexpected 4B experiment configuration")
    for name, digest in cfg["sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"experiment input digest mismatch: {name}")
    queues = {p.relative_to(ROOT).as_posix() for p in
              (ROOT / "tasks/generation-v1/output").glob("*/review_queue*.jsonl")}
    if not queues or queues - cfg["sha256"].keys():
        raise ValueError("review queue inventory changed")
    return cfg


def plan(cfg, *, run=None):
    """Build argv arrays, never dispatch them or access the frozen inputs."""
    base = ["--model", cfg["model"], "--revision", cfg["revision"],
            "--dtype", cfg["dtype"], "--quantization", cfg["quantization"]]
    options = []
    for key, value in cfg["training"].items():
        options.append("--" + key.replace("_", "-"))
        options.extend(value if isinstance(value, list) else [str(value)])
    arms = {}
    for arm, source in cfg["arms"].items():
        out = (run or RUN) / arm
        evaluation = ["python", "-B", "-m", "distillation_mvp.evaluate", "--experiment", arm,
                      *base, "--input", "distillation_mvp/eval/eval.jsonl",
                      "--manifest", "distillation_mvp/eval/manifest.json",
                      "--teacher-ledger", "distillation_mvp/data/E1/teacher_eval_reference.jsonl",
                      "--output-dir", (out / "evaluation").as_posix()]
        training = None
        if source is not None:
            adapter = (out / "adapter").as_posix()
            evaluation.extend(["--adapter", adapter])
            data = out / "data"
            training = ["python", "-B", "train_qlora.py", *base, "--local-files-only",
                        "--gradient-checkpointing", *options, "--train", (data / "train.jsonl").as_posix(),
                        "--dev", (data / "dev.jsonl").as_posix(),
                        "--data-manifest", (data / "manifest.json").as_posix(), "--output", adapter]
        arms[arm] = {"train": training, "evaluate": evaluation}
    return {"status": "plan_only", "config_sha256": sha256(CONFIG), "dev": cfg["dev"], "arms": arms}


def human_evaluation():
    """Protocol only. Do not create gold labels, inspect evaluation rows or assign reviewers."""
    return {
        "status": "proposed_only", "policy_version": POLICY_VERSION,
        "selection": "设置锁定后，由独立保管人按事先登记的普通评测范围取样。禁止根据模型结果筛题。",
        "isolation": "与训练、开发、生成、教师复核和调参隔离。记录评审人、批次、接触历史和利益冲突。",
        "blind_fields": ["anonymous_id", "rules", "user_input", "history", "context"],
        "review": [
            "经另行批准后，由未接触提案、教师标签或模型结果的人工评审独立作答。保留原始决定和理由。",
            "若采用双人复核，先锁定各自答案，分歧再由独立人工仲裁。未决条目不计作金标，披露缺失原因。",
            "澄清与高风险单独报告，风险交有资质者复核。不得把信息不足或失败转成 other。",
        ],
        "reference_contract": {
            "source": "independent_human_gold", "label_state": "human_approved",
            "required": ["id", "input_fingerprint", "policy_version", "review_batch_id", "label"],
            "labels": list(LABELS), "binding": "仅保管人可将匿名号回连至原 ID 和输入指纹。",
        },
        "scoring": "三组匹配同一批人工参考。报告匹配数、缺失数、无效输出数、准确率、宏 F1 和混淆矩阵。"
                   "无效输出计错。教师一致率和人工准确率分列，均不能作为临床验证。",
        "independent_accuracy": None, "macro_f1": None, "matched": None,
    }


def offline(admitted, directory, output, **pricing):
    """Bind the current admission and disjoint JEV queue to a print-only comparison."""
    from . import p3_dev_v2, p3_jev
    from .evaluate import MAX_NEW_TOKENS

    output = p3_jev._target(output)
    intake_path = admitted.with_name("manifest.json")
    intake_digest = sha256(intake_path)
    queue, pending = p3_jev.pending_queue(admitted, directory)
    intake = read(intake_path)
    if (intake.get("schema") not in {"p3-intake-v2", "p3-intake-v3"} or sha256(intake_path) != intake_digest
            or intake["outputs"]["admitted.jsonl"]["sha256"] != queue["admission_sha256"]
            or intake["admitted"] != len(pending)):
        raise ValueError("expected verified intake-v2 or intake-v3")
    budget = p3_jev.estimate(queue, **pricing)
    cfg = load_config()
    base = read((ROOT / cfg["arms"]["E1"]).with_name("manifest.json"))["outputs"]["train.jsonl"]
    dev = p3_dev_v2.plan()
    version = intake["schema"] + "-" + queue["admission_sha256"][:12]
    run = RUN.parent / ("comparison-" + version)
    # Keep the old singleton packaging pathway and any artifacts it created separate.
    comparison = plan(cfg, run=run)
    comparison.update({
        "model": cfg["model"], "revision": cfg["revision"], "dtype": cfg["dtype"],
        "quantization": cfg["quantization"], "training": cfg["training"],
        "dev": {"partition": dev["partition"], "status": dev["status"], "targets": dev["targets"],
                "shared_between": ["E1", "E1+"], "packaging_enabled": False,
                "gate": "仅提案配额。待批准、独立生成、去重、复核和定版。禁止使用旧版 100 个单条族的 --prepare。"},
        "gates": [
            "保留 E1 原序，新增数据仅接纳三教师一致或 Nayang 对完整分歧证据作出的有理由裁决。",
            "两组使用相同字节的独立开发集，先在 CPU 验证数据清单、分词长度及损失掩码。",
            "训练和评测分别取得授权。先比较开发集，冻结设置后再做最终评测。禁止用评测输入调参。",
        ],
        "evaluation": {"decoding": "greedy", "thinking_enabled": False, "max_new_tokens": MAX_NEW_TOKENS,
                       "teacher_reference": ["agreement", "macro_f1", "per_label", "confusion_matrix"],
                       "diagnostics": ["format", "latency", "clarify", "high_risk"],
                       "teacher_agreement": None, "independent_accuracy": None},
    })
    return _publish(output, {"pending.jsonl": pending, "budget.json": [budget],
                             "experiments.json": [comparison], "human_evaluation.json": [human_evaluation()]}, {
        "kind": "p3_e1plus_offline_plan", "version": version, "status": "plan_only",
        "intake_manifest_sha256": intake_digest, "admission_sha256": queue["admission_sha256"],
        "jev_manifest_sha256": sha256(directory / "manifest.json"), "policy_sha256": queue["policy_sha256"],
        "e1_manifest_sha256": queue["e1_manifest_sha256"], "e1_train": base,
        "pending_jev": len(pending), "families": queue["families"], "generator_models": queue["generator_models"],
        "quarantined": intake["quarantine"], "challenges_excluded": intake["challenges_excluded"],
        "live_attempts": 0, "authorized_attempts": 0, "trainable_additions": 0,
        "e1plus_rows_if_all_approved": base["rows"] + len(pending),
        "published_train_sha256": None, "published_dev_sha256": None, "gpu_runs": 0,
    })


def _identity(row):
    return {"id": row["id"], "family_id": row["family_id"], "input_fingerprint": input_fingerprint(row),
            "normalized_sha256": normalized_hash(row), "scenario_sha256": scenario_hash(row)}


def dev_exclusions(cfg, extra):
    # All raw train candidates, including held families, remain train-side forever.
    rows = train_pool() + list(extra)
    for name in cfg["sha256"]:
        if Path(name).name.startswith("review_queue"):
            rows.extend(strict_rows(ROOT / name))
    return exclusions() + [_identity(row) for row in rows]


def validate_dev(rows, blocked):
    """New singleton families only. Matrix names are strata, never reused as actual family IDs."""
    strata = {r["family"] for r in read(MATRIX)["families"]}
    covered, counts = set(), Counter()
    reserved = Reserved(blocked)
    result = []
    indexes = {key: set() for key in ("id", "family_id", "input_fingerprint",
                                     "normalized_sha256", "scenario_sha256")}
    for row in rows:
        if (row.get("partition") != DEV["partition"] or row.get("stratum") not in strata
                or type(row.get("family_size")) is not int or row["family_size"] != 1
                or row.get("disposition") != "classify"
                or row.get("risk_trigger") is not None or row.get("risk_review_status") != "not_assessed"
                or row.get("source") not in ("gpt_synthetic", "claude_synthetic")
                or row.get("generator_model") != MODELS[row["source"].removesuffix("_synthetic")]
                or any(not isinstance(row.get(k), str) or not row[k].strip()
                       for k in ("id", "family_id", "scenario", "generator_model", "generation_batch"))
                or not isinstance(row.get("tags"), list)):
            raise ValueError("invalid Dev-v2 partition, source, family or challenge status")
        reserved.reject(row)
        if not row["family_id"].startswith("dev-v2-") or row["id"] != row["family_id"] + "-1":
            raise ValueError("expected new Dev-v2 ID and family")
        # Only the existing three-teacher/adjudicated proof can produce a target.
        item = _sft(row, allow_fixture=False)
        if row["status"] == "human_adjudicated" and row.get("evidence_sha256") != evidence_sha256(row):
            raise ValueError("unbound Dev-v2 adjudication")
        check_dialogue(row)
        for key, value in _identity(row).items():
            if value in indexes[key]:
                raise ValueError(f"duplicate Dev-v2 {key}")
            indexes[key].add(value)
        result.append(item)
        counts[row["final_label"]] += 1
        covered.add(row["stratum"])
    if counts != {k: DEV["per_final_label"] for k in LABELS} or covered != strata:
        raise ValueError("need 25 accepted rows per final label covering all 34 strata")
    return result


def prepare(cfg, accepted, expected_manifest, expected_dev):
    """After separate approval, bind both arms to the same Dev-v2. No model invocation."""
    base_path = ROOT / cfg["arms"]["E1"]
    plus_path = ROOT / cfg["arms"]["E1+"]
    plus_manifest = plus_path.with_name("manifest.json")
    if not accepted.resolve().is_relative_to((RUN.parent / "dev-v2").resolve()):
        raise ValueError("use the isolated runs/project-03/dev-v2 input directory")
    if sha256(plus_manifest) != expected_manifest or sha256(accepted) != expected_dev:
        raise ValueError("E1+ manifest or accepted Dev-v2 input changed")
    receipt = read(plus_manifest)
    from .p3_intake import _snapshot
    historical_digest = _snapshot()[0]["outputs"]["admitted.jsonl"]["sha256"]
    if receipt.get("admission_sha256") != historical_digest:
        raise ValueError("singleton dev preparation is restricted to the legacy v1 admission")
    train = receipt["outputs"]["train.jsonl"]
    legacy = read(base_path.with_name("manifest.json"))
    base, plus = strict_rows(base_path), strict_rows(plus_path)
    if (receipt.get("kind") != "p3_sft" or receipt.get("arm") != "E1+"
            or receipt["policy_version"] != POLICY_VERSION or train["rows"] != len(plus)
            or train["sha256"] != sha256(plus_path) or receipt["e1_train_sha256"] != sha256(base_path)
            or receipt["e1_manifest_sha256"] != cfg["sha256"]["data/E1/manifest.json"]
            or receipt["frozen_eval_sha256"] != legacy["frozen_eval_sha256"]
            or receipt["extension_rows"] != len(plus) - len(base)
            or len(base) != 999 or len(plus) <= len(base) or plus[:len(base)] != base):
        raise ValueError("E1+ must extend the exact 999 original rows in order")
    additions = plus[len(base):]
    held = Reserved(exclusions())
    for item in additions:
        verify_sft(item)
        held.reject(item["evidence"])
        if item["evidence"].get("partition") != "train-v1":
            raise ValueError("E1+ additions must be train-v1")
    blocked = dev_exclusions(cfg, [item["evidence"] for item in additions])
    dev = validate_dev(strict_rows(accepted), blocked)
    if sha256(plus_manifest) != expected_manifest or sha256(accepted) != expected_dev:
        raise ValueError("inputs changed during preparation")
    metadata = {"kind": "p3_sft", "dev_version": "dev-v2", "accepted_dev_sha256": expected_dev,
                "e1plus_manifest_sha256": expected_manifest, "config_sha256": sha256(CONFIG)}
    return {arm: _publish(RUN / arm / "data", {"train.jsonl": rows, "dev.jsonl": dev},
                          {**metadata, "arm": arm})
            for arm, rows in (("E1", base), ("E1+", plus))}


def audit_checkpoints(output):
    """Validate structure using the recorded spec only. Never load serialized tensors."""
    spec = read(output / "run_manifest.json")["run_spec"]
    result = {}
    for folder in sorted(output.glob("checkpoint-*")):
        try:
            validate_checkpoint(output, folder, spec)
            status = "eligible_against_saved_spec_only"
        except ValueError as exc:
            status = str(exc)
        result[folder.name] = status
    if not result:
        raise ValueError("no checkpoints")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-run", type=Path, action="append", default=[])
    parser.add_argument("--prepare", nargs=3, metavar=("DEV_ACCEPTED", "E1PLUS_MANIFEST_SHA256", "DEV_SHA256"))
    parser.add_argument("--offline", type=Path, nargs=3, metavar=("ADMITTED", "JEV_PLAN", "OUTPUT"),
                        help="write a plan only, using the verified intake-v2 and its existing JEV plan")
    parser.add_argument("--credits-per-request", help="default is the historical estimate of 1 credit")
    parser.add_argument("--cost-per-credit", help="optional unit price, supplied with --currency")
    parser.add_argument("--currency", help="three-letter currency code for that price")
    args = parser.parse_args(argv)
    pricing = {k: getattr(args, k) for k in ("credits_per_request", "cost_per_credit", "currency")}
    if args.offline:
        if args.prepare or args.checkpoint_run:
            parser.error("--offline cannot prepare training packages or inspect checkpoints")
        try:
            print(json.dumps(offline(*args.offline, **pricing), ensure_ascii=False, indent=2))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    if any(v is not None for v in pricing.values()):
        parser.error("pricing only applies to --offline")
    cfg = load_config()
    report = plan(cfg)
    if args.checkpoint_run:
        report["checkpoints"] = {str(output): audit_checkpoints(output) for output in args.checkpoint_run}
    if args.prepare:
        report["packages"] = prepare(cfg, Path(args.prepare[0]), *args.prepare[1:])
        report["status"] = "packaged_only"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
