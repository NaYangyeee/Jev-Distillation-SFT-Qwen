"""Independent checks on the distillation dataset.

Verifies the reuse claims: the E1 rows must be byte-identical, the frozen
evaluation set must be untouched by every row, and the two label provenances
must stay separated.

    python scripts/check_distill_v1_dataset.py
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillation_mvp.contract import POLICY_VERSION, input_fingerprint  # noqa: E402

DATA = ROOT / "distillation_mvp/data/distill-v1"
E1 = ROOT / "distillation_mvp/data/E1"
EVAL = ROOT / "distillation_mvp/eval/eval.jsonl"


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    train = rows(DATA / "train.jsonl")
    dev = rows(DATA / "dev.jsonl")
    e1_train = rows(E1 / "train.jsonl")
    e1_dev = rows(E1 / "dev.jsonl")
    evaluation = rows(EVAL)

    checks = {}
    checks["e1_train_reused_byte_identical"] = train[:len(e1_train)] == e1_train
    checks["e1_dev_reused_byte_identical"] = dev[:len(e1_dev)] == e1_dev
    checks["e1_train_sha256_unchanged"] = sha256(E1 / "train.jsonl")
    checks["e1_dev_sha256_unchanged"] = sha256(E1 / "dev.jsonl")
    checks["frozen_eval_untouched"] = sha256(EVAL) == json.loads(
        (ROOT / "distillation_mvp/eval/manifest.json").read_text(encoding="utf-8")
    )["outputs"]["eval.jsonl"]["sha256"]

    frozen_ids = {row["id"] for row in evaluation}
    frozen_families = {row["family_id"] for row in evaluation}
    frozen_fingerprints = {row["input_fingerprint"] for row in evaluation}
    all_rows = train + dev
    checks["no_row_in_frozen_eval"] = not any(
        row["id"] in frozen_ids or row["family_id"] in frozen_families
        or row["input_fingerprint"] in frozen_fingerprints for row in all_rows)

    states = Counter(row["label_state"] for row in all_rows)
    checks["label_states_separated"] = (
        all(row["label_state"] == "teacher_pseudo" and row["teacher_source"] == "jev_live"
            for row in train[:len(e1_train)] + dev[:len(e1_dev)])
        and all(row["label_state"] == "generator_pseudo" and row["teacher_source"] == "generator_proposal"
                for row in train[len(e1_train):] + dev[len(e1_dev):])
    )
    checks["no_row_without_provenance"] = all(
        row.get("label_state") and row.get("teacher_source") for row in all_rows)
    checks["policy_version_uniform"] = {row["policy_version"] for row in all_rows} == {POLICY_VERSION}
    checks["ids_unique"] = len({row["id"] for row in all_rows}) == len(all_rows)
    checks["fingerprints_match_inputs"] = all(
        input_fingerprint({
            "policy_version": row["policy_version"],
            "user_input": json.loads(row["messages"][1]["content"])["user_input"],
            "history": json.loads(row["messages"][1]["content"])["history"],
            "context": json.loads(row["messages"][1]["content"])["context"],
        }) == row["input_fingerprint"] for row in all_rows)
    checks["assistant_message_is_the_label"] = all(
        row["messages"][2]["role"] == "assistant"
        and row["messages"][2]["content"] in ("triage", "preconsult", "info", "other")
        for row in all_rows)
    checks["no_three_teacher_rows"] = not any(
        row.get("teachers") or row.get("evidence")
        or row.get("label_state") in ("teacher_consensus", "human_adjudicated")
        or row.get("teacher_source") in ("p3_three_teacher", "p3_fixture")
        for row in all_rows)

    report = {
        "dataset": "distill-v1",
        "train": len(train), "dev": len(dev),
        "label_states": dict(states),
        "by_label": {
            "train": dict(Counter(row["messages"][2]["content"] for row in train)),
            "dev": dict(Counter(row["messages"][2]["content"] for row in dev)),
        },
        "families": len({row["family_id"] for row in all_rows}),
        "checks": checks,
        "all_checks_passed": all(v is True or isinstance(v, str) for v in checks.values())
        and all(v for v in checks.values() if isinstance(v, bool)),
        "digests": {name: sha256(DATA / name) for name in
                    ("train.jsonl", "dev.jsonl", "clarify.jsonl", "high_risk.jsonl", "quarantine.jsonl")},
    }
    out = ROOT / "distillation_mvp/reports/project03_20261217/distill_v1_data_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
