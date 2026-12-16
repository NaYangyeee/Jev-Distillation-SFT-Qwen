"""Verify the Claude-side correction with the repository's own admission code.

Two independent checks, neither of which modifies a Codex-owned module:

  A. distillation_mvp.p3_revision inspect  — the real revision intake. It
     re-derives the correction request, checks the bundle digests, validates
     every candidate, checks the dialogue, rejects reserved rows, compares the
     raw projection, runs validate_family per family, requires the revised
     fingerprints to differ, checks the change log coverage and format, checks
     scenario reuse, and runs the duplicate and near-duplicate screen.

  B. distillation_mvp.p3_intake.screen — the real intake screen, run over the
     corrected delivery with a locally filtered copy of the semantic screening
     notes so the mechanical result is visible once those notes are closed.
     The committed configs/p3_family_screen.json is never written.

    python scripts/verify_claude_v2_correction.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillation_mvp import p3_intake, p3_revision  # noqa: E402
from distillation_mvp.p3_guard import MODELS  # noqa: E402

BUNDLE = ROOT / "distillation_mvp/runs/project-03/inbox/claude/claude-r1"
RECORD = ROOT / "distillation_mvp/tasks/generation-v1/revisions/claude-v2"
FIRST = ROOT / "distillation_mvp/tasks/generation-v1/output/claude"
OUT = ROOT / "distillation_mvp/reports/project03_20261215/revision_verification.json"


def corrected_deliveries():
    """The corrected delivery as the intake would see it, for the mechanical screen."""
    cards = {task["generation_batch"]: task for task in p3_intake.generation_tasks()}
    review = [json.loads(line) for line in
              (RECORD / "review_queue.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows, held, challenges = [], set(), []
    for row in review:
        # The corrected families are uniform: every variant is MiniMax-M3.
        item = p3_intake.validate(row, "claude", cards, model=p3_intake.SUPPLEMENT)
        rows.append({**item, "generator_model": p3_intake.SUPPLEMENT})
    for row in [json.loads(line) for line in
                (FIRST / "review_queue-part2.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]:
        # The four families carried from the earlier completion keep their split.
        item = p3_intake.validate(row, "claude", cards, model=p3_intake.MIXED)
        rows.append({**item, "generator_model": MODELS["claude"] if row["id"].endswith("-1")
                     else p3_intake.SUPPLEMENT})
    for kind in ("clarify", "high_risk"):
        for row in [json.loads(line) for line in
                    (FIRST / f"{kind}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]:
            challenges.append(p3_intake.validate(row, "claude", cards, kind=kind))
    return rows, held, challenges, {}


def screen_with(deliveries, findings_override=None):
    original = p3_intake.DECISIONS
    if findings_override is not None:
        temp = ROOT / ".tmp_family_screen.json"
        temp.write_text(json.dumps(findings_override, ensure_ascii=False, indent=2), encoding="utf-8")
        p3_intake.DECISIONS = temp
    try:
        return p3_intake.screen(deliveries)
    finally:
        p3_intake.DECISIONS = original


def main():
    out_dir = ROOT / ".tmp_revision_audit"
    if out_dir.exists():
        for path in sorted(out_dir.iterdir()):
            path.unlink()
        out_dir.rmdir()
    receipt = p3_revision.receive(BUNDLE, out_dir)
    print("A. p3_revision inspect")
    for key in ("version", "status", "review_status", "admission_changes", "trainable", "live_calls"):
        print(f"   {key} = {json.dumps(receipt.get(key), ensure_ascii=False)}")
    print(f"   families = {len(receipt['families'])}")

    findings = json.loads(p3_intake.DECISIONS.read_text(encoding="utf-8"))
    repaired = sorted({row["family_id"] for row in corrected_deliveries()[0]} & set(findings.get("hold", {})))
    closed = {key: value for key, value in findings.items() if key != "hold"}
    closed["hold"] = {key: value for key, value in findings.get("hold", {}).items() if key not in repaired}

    report_b, data_b = screen_with(corrected_deliveries(), closed)
    print()
    print("B. p3_intake.screen over the corrected delivery, screening notes closed locally")
    print(f"   quarantined families = {len(data_b['quarantine.jsonl'])}")
    print(f"   admitted rows        = {len(data_b['admitted.jsonl'])}")
    print(f"   history errors       = {report_b['history_or_context_errors']}")
    print(f"   near-duplicate hits  = {len(report_b['near_hits'])}")
    print(f"   exact duplicates     = {report_b['exact_input_duplicates']}")
    for row in data_b["quarantine.jsonl"]:
        print("   ", row["family_id"], row["reasons"], str(row.get("detail"))[:70])
    claude = report_b["sides"]["claude"]
    print(f"   Claude side: {claude['candidates']} candidates, {claude['families']} families, "
          f"{claude['jev_offline']} admitted")
    print(f"   proposals: {claude['proposals']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "revision": "claude-r1",
        "check_a_p3_revision_inspect": {
            "status": receipt["status"],
            "review_status": receipt["review_status"],
            "admission_changes": receipt["admission_changes"],
            "trainable": receipt["trainable"],
            "live_calls": receipt["live_calls"],
            "families": len(receipt["families"]),
            "file_sha256": receipt["sha256"],
            "request_sha256": receipt["request_sha256"],
            "provenance": receipt["provenance"],
        },
        "check_b_intake_screen_notes_closed_locally": {
            "quarantined_families": len(data_b["quarantine.jsonl"]),
            "admitted_rows": len(data_b["admitted.jsonl"]),
            "history_or_context_errors": report_b["history_or_context_errors"],
            "near_hits": len(report_b["near_hits"]),
            "exact_input_duplicates": report_b["exact_input_duplicates"],
            "claude_side": report_b["sides"]["claude"],
            "gpt_side": report_b["sides"]["gpt"],
        },
        "families_with_closed_notes": repaired,
        "note": "The committed configs/p3_family_screen.json was not written. Closing those notes "
                "requires a reviewer to read the corrected families first.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print()
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
