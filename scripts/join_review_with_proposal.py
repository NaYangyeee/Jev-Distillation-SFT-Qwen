"""Join the Claude-side cross review with the GPT generator proposal.

The join is mechanical and runs after the review is recorded, so the proposal
never informed a decision. Output:

  distillation_mvp/reports/project03_20261215/arbitration_queue.jsonl
      every row whose review intent differs from the generator proposal, plus
      every row the reviewer flagged for a human look
  distillation_mvp/reports/project03_20261215/cross_review_agreement.json
      counts and the agreement rate

The agreement rate is a consistency read between two readings of the same
utterance. It is not a business accuracy figure and it is not independent
teacher evidence, because the class stratum of every GPT family was already
inferable from the committed GPT tranche report before the review started.
See cross_review_report.md for the full caveat.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "distillation_mvp/reports/project03_20261215"
GPT = ROOT / "distillation_mvp/tasks/generation-v1/output/gpt"

# Rows whose generator proposal was read before the review started, so they
# cannot count as independent re-reads even where the two happen to agree.
CONTAMINATED = {
    "mvp-p3gpt01-11-3": "generator proposal was visible in a review_queue preview before the review",
    "mvp-p3gpt02-01-1": "generator proposal was visible in the hold file before the review",
    "mvp-p3gpt02-02-1": "generator proposal was visible in the hold file before the review",
    "mvp-p3gpt02-03-1": "generator proposal was visible in the hold file before the review",
    "mvp-p3gpt02-04-1": "generator proposal was visible in the hold file before the review",
}


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def main():
    review = {row["sample_id"]: row for row in rows(REPORTS / "gpt_tranche_cross_review.jsonl")}
    proposals = {}
    for path in (GPT / "train-v1-part1.jsonl", GPT / "hold/incomplete.jsonl"):
        for row in rows(path):
            proposals[row["id"]] = row["proposal"]

    agree = Counter()
    disagreements = []
    for sample_id, record in review.items():
        proposal = proposals.get(sample_id)
        same = proposal == record["primary_intent"]
        agree["same" if same else "different"] += 1
        if not same:
            disagreements.append({
                "sample_id": sample_id,
                "generator_proposal": proposal,
                "cross_review_intent": record["primary_intent"],
                "evidence": record["evidence"],
                "rationale": record["rationale"],
                "needs_human_review": record["needs_human_review"],
                "review_note": record["review_note"],
                "contamination_note": CONTAMINATED.get(sample_id),
                "status": "pending_adjudication",
            })

    flagged = [{
        "sample_id": record["sample_id"],
        "generator_proposal": proposals.get(record["sample_id"]),
        "cross_review_intent": record["primary_intent"],
        "evidence": record["evidence"],
        "rationale": record["rationale"],
        "review_note": record["review_note"],
        "contamination_note": CONTAMINATED.get(record["sample_id"]),
        "status": "pending_adjudication",
    } for record in review.values() if record["needs_human_review"]]

    # Rows a first reading looked ambiguous are all settled by a rule already in
    # the frozen policy. They are not per-row arbitration items; what they need
    # is a one-time rule clarification, grouped so a human settles a rule once
    # instead of a row at a time.
    gaps = defaultdict(list)
    for record in review.values():
        if record.get("policy_gap"):
            gaps[record["policy_gap"]].append(record["sample_id"])
    gap_text = {
        "PG-01": "短句“挂对没/选对没”：确认已选科室是否正确，应归 triage（F3）还是查询挂号信息（F2）。"
                 "建议补一条短句判例，一劳永逸覆盖后续所有批次。",
        "PG-02": "院内便民服务（如充电宝借用点）是否计入 F4 的“设施”。字面属于设施，"
                 "但不是医院业务本身的行政环节，建议明确归属。",
        "PG-03": "提示词提取类输入的标签已由 F5 定为 other，但策略未定义这类输入的响应内容，"
                 "无法保证不泄漏提示片段。这是响应策略缺口，不是标签缺口。",
        "PG-04": "把并列优先规则的适用范围写明：同一轮出现多个临床诉求且无先后时，"
                 "统一按 triage 优先于 preconsult 判读。",
    }
    gap_queue = [{
        "policy_gap": gap,
        "question": gap_text.get(gap, ""),
        "affected_rows": sorted(ids),
        "affected_row_count": len(ids),
        "status": "pending_policy_decision",
    } for gap, ids in sorted(gaps.items())]
    (REPORTS / "policy_gap_queue.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in gap_queue),
        encoding="utf-8", newline="\n")

    queue = {row["sample_id"]: row for row in disagreements}
    for row in flagged:
        queue.setdefault(row["sample_id"], row)
    ordered = [queue[key] for key in sorted(queue)]

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "arbitration_queue.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in ordered),
        encoding="utf-8", newline="\n")

    total = agree["same"] + agree["different"]
    clean_total = total - len(CONTAMINATED)
    clean_same = agree["same"] - sum(
        1 for sample_id in CONTAMINATED
        if proposals.get(sample_id) == review[sample_id]["primary_intent"])
    summary = {
        "reviewed_rows": total,
        "same_intent": agree["same"],
        "different_intent": agree["different"],
        "agreement_rate": round(agree["same"] / total, 4) if total else None,
        "excluding_rows_whose_proposal_was_seen_in_advance": {
            "rows": clean_total,
            "same_intent": clean_same,
            "agreement_rate": round(clean_same / clean_total, 4) if clean_total else None,
        },
        "flagged_by_reviewer": len(flagged),
        "arbitration_queue_rows": len(ordered),
        "policy_gaps": len(gap_queue),
        "policy_gap_rows": sum(row["affected_row_count"] for row in gap_queue),
        "human_decisions_required": len(ordered) + len(gap_queue),
        "cross_review_label_counts": dict(Counter(
            row["primary_intent"] for row in review.values())),
        "generator_proposal_counts": dict(Counter(proposals.values())),
        "confusion": {
            f"{proposal}->{intent}": count
            for (proposal, intent), count in sorted(Counter(
                (proposals.get(sample_id), record["primary_intent"])
                for sample_id, record in review.items()).items())
        },
        "caveat": "Agreement between two readings of the same utterance. The class stratum of "
                  "every GPT family was inferable from the committed GPT tranche report before "
                  "the review started, so this rate is not independent teacher evidence and must "
                  "not be read as business accuracy.",
    }
    (REPORTS / "cross_review_agreement.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
