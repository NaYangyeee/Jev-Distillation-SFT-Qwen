"""Verify the claude-r2 correction against the repository's own intake screen.

Assembles the full 36-family Claude delivery the way the intake would see it
after the correction is applied, then runs distillation_mvp.p3_intake.screen
twice: once with the semantic screening notes as they stand, and once with a
local copy in which the notes for the repaired families are closed.

The committed configs/p3_family_screen.json is never written.

    python scripts/verify_claude_r2_correction.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillation_mvp import p3_intake  # noqa: E402
from distillation_mvp.p3_guard import MODELS  # noqa: E402

FIRST = ROOT / "distillation_mvp/tasks/generation-v1/output/claude"
R1 = ROOT / "distillation_mvp/tasks/generation-v1/revisions/claude-v2"
R2 = ROOT / "distillation_mvp/tasks/generation-v1/revisions/claude-v3"
OUT = ROOT / "distillation_mvp/reports/project03_20261217"


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def screen(deliveries, findings=None):
    original = p3_intake.DECISIONS
    temp = None
    if findings is not None:
        temp = ROOT / ".tmp_family_screen_r2.json"
        temp.write_text(json.dumps(findings, ensure_ascii=False, indent=2), encoding="utf-8")
        p3_intake.DECISIONS = temp
    try:
        return p3_intake.screen(deliveries)
    finally:
        p3_intake.DECISIONS = original
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    followup = json.loads((ROOT / "distillation_mvp/reports/project03_20261216/followup.json").read_text(encoding="utf-8"))
    repaired = {item["family_id"] for item in followup["families"]}

    r1 = {row["id"]: row for row in rows(R1 / "review_queue.jsonl")}
    r2 = {row["id"]: row for row in rows(R2 / "review_queue.jsonl")}
    carried = {row["id"]: row for row in rows(FIRST / "review_queue-part2.jsonl")}
    cards = {task["generation_batch"]: task for task in p3_intake.generation_tasks()}

    # the delivery the intake would see: r2 for the repaired families, r1 for
    # the rest of the first tranche, the carried families unchanged
    delivered, challenges = {}, []
    for row_id, row in r2.items():
        delivered[row_id] = row
    for row_id, row in r1.items():
        if row["family_id"] not in repaired and row_id not in delivered:
            delivered[row_id] = row
    for row_id, row in carried.items():
        delivered.setdefault(row_id, row)

    # Mirror p3_intake._deliveries: the carried families keep their split
    # (variant 1 MiniMax-M3.1-Flash, variants 2 and 3 MiniMax-M3); every other
    # family carries one model across its three variants.
    assembled = []
    for row_id, row in delivered.items():
        checked = p3_intake.validate(row, "claude", cards, model=row["generator_model"])
        model = row["generator_model"]
        if row_id in carried:
            model = MODELS["claude"] if row["id"].endswith("-1") else p3_intake.SUPPLEMENT
        assembled.append({**checked, "generator_model": model})
    for kind in ("clarify", "high_risk"):
        for row in rows(FIRST / f"{kind}.jsonl"):
            challenges.append(p3_intake.validate(row, "claude", cards, kind=kind))

    deliveries = (assembled, set(), challenges, {})
    findings = json.loads(p3_intake.DECISIONS.read_text(encoding="utf-8"))
    closed = {key: value for key, value in findings.items() if key != "hold"}
    closed["hold"] = {key: value for key, value in findings.get("hold", {}).items()
                      if key not in repaired}

    report_a, data_a = screen(deliveries)
    report_b, data_b = screen(deliveries, closed)

    lineage = rows(OUT / "claude_r2_lineage.jsonl")
    summary = {
        "revision": "claude-r2",
        "families_repaired": len(repaired),
        "rows_in_repair": len(r2),
        "delivery_rows": len(assembled),
        "run_a_notes_open": {
            "quarantined_families": len(data_a["quarantine.jsonl"]),
            "reasons": dict(Counter(reason for item in data_a["quarantine.jsonl"]
                                    for reason in item["reasons"])),
            "history_or_context_errors": report_a["history_or_context_errors"],
            "near_hits": len(report_a["near_hits"]),
        },
        "run_b_notes_closed_locally": {
            "quarantined_families": len(data_b["quarantine.jsonl"]),
            "history_or_context_errors": report_b["history_or_context_errors"],
            "near_hits": len(report_b["near_hits"]),
            "exact_input_duplicates": report_b["exact_input_duplicates"],
            "admitted_rows": len(data_b["admitted.jsonl"]),
            "claude_side": report_b["sides"]["claude"],
        },
        "lineage": {
            "rows": len(lineage),
            "input_changed_vs_first_tranche": sum(
                1 for row in lineage if row["input_changed_vs_first_tranche"]),
            "input_unchanged_vs_first_tranche": sum(
                1 for row in lineage if row["input_changed_vs_first_tranche"] is False),
            "changed_fields": dict(Counter(
                field for row in lineage for field in row["changed_fields"])),
            "generator_models": dict(Counter(row["claude_r2"]["generator_model"] for row in lineage)),
        },
        "near_duplicate_examples": report_b["near_hits"][:6],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "claude_r2_verification.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
