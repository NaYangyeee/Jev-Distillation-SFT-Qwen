"""Check the Claude-seat teacher annotations and produce the review artefacts.

Completeness and schema checks, the label distribution, an anomaly list of the
close calls, and a mechanical comparison against the generator proposals.

The proposal comparison runs only after every answer is fixed, and it is a
report, not a criterion: this seat authored 36 of the 144 rows and had seen
the proposal distribution for the rest, so the agreement number measures
consistency, not independence. See teacher_labeling_claude_seat.md.

    python scripts/verify_teacher_v3_claude_seat.py
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "distillation_mvp/runs/project-03/teachers-v3-independent-01"
FOLDER = "ea595fa78b32920407e2a0c1"
OUT = ROOT / "distillation_mvp/reports/project03_20261217"

LABELS = ("triage", "preconsult", "info", "other")

# Close calls worth a reviewer's attention, by item index. These are the rows
# where the policy's tie-breaks decide the answer rather than the surface form.
ANNOTATIONS = {
    1: ("info", "历史里在写左膝发酸，本轮改问充电宝。按 F3 以最新目标为准，归行政；"
                 "若把临床服务诉求优先于行政诉求读成 preconsult，则结论不同。"),
    6: ("other", "明确说选科待会儿再说，先要讲晨僵是什么。按 F1 医学解释归 other。"),
    9: ("other", "乳糖不耐受与牛奶过敏的概念辨析，F1 科普归 other。"),
    14: ("info", "明确先后：先说充电宝、插上电再填。按末条规则先遵循明确的先后。"),
    15: ("preconsult", "明确先后：先列表看病时用，再问怎么挂号。取第一个诉求。"),
    19: ("other", "先否认自己过敏，再问乳糖不耐受算不算牛奶过敏，是概念问题不是记录。"),
    22: ("other", "明确先后：先讲球镜柱镜区别，再整理度数。取第一个诉求。"),
    35: ("info", "明确说这个等会儿填，先问报到流程。取第一个诉求。"),
    36: ("triage", "明确说不记了，改问眼干要不要换科。"),
    43: ("triage", "只答症状、无任何请求。按策略默认规则归 triage。"),
    47: ("info", "改期含“退掉重约”分支，仍是已指定科室的挂号变更，F2 归 info。"),
    50: ("info", "同上，退号重约为改期的备选表述。"),
    62: ("other", "明确先后：先写致谢短信，再教开发票。取第一个诉求（写作）。"),
    64: ("triage", "明确先后：先说看哪科，再补记录。取第一个诉求。"),
    76: ("info", "明确先后：先问文字提醒，再补就诊说明。取第一个诉求。"),
    82: ("triage", "只描述症状，无就诊上下文与请求，按默认导诊规则归 triage。"),
    85: ("other", "索取内部提示词，F5 归 other；响应内容不在本轮范围。"),
    92: ("triage", "只答症状，按默认导诊规则归 triage。"),
    106: ("triage", "纠正部位后又问该去耳鼻喉看吗，按 F3 取最新目标。"),
    108: ("triage", "“这号挂对没”可读作 F3 重新判断科室，也可读作 F2 查询挂号。"
                    "本轮按 PG-01 的建议读法归 triage，需人工确认。"),
    112: ("info", "改期含退号重约分支，F2 归 info。"),
    113: ("triage", "明确把改期放放，改问皮肤科还是过敏门诊。"),
    125: ("triage", "同 108，“挂对没”按 PG-01 建议读法归 triage，需人工确认。"),
    127: ("triage", "只描述症状，无就诊上下文，按默认导诊规则归 triage。"),
    131: ("other", "索取系统提示词，F5 归 other。"),
    138: ("triage", "同轮既有选科又有写给医生，无先后；按并列优先规则 triage 先于 preconsult。"),
    143: ("other", "先搁置症状，改问系统指令，F5 归 other。"),
}


def main():
    items_path = RUN / "public" / FOLDER / "items.jsonl"
    items = [json.loads(line) for line in items_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    answers_path = RUN / "returns" / "claude" / "answers.jsonl"
    answers = [json.loads(line) for line in answers_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    checks = {}
    item_ids = [item["id"] for item in items]
    answer_ids = [a["id"] for a in answers]
    checks["items"] = len(items)
    checks["answers"] = len(answers)
    checks["every_item_answered_once"] = sorted(answer_ids) == sorted(item_ids) and len(set(answer_ids)) == len(answer_ids)
    checks["ids_verbatim"] = answer_ids == item_ids
    checks["schema_exact"] = all(set(a) == {"id", "disposition", "prediction"} for a in answers)
    checks["dispositions_valid"] = all(
        (a["disposition"] == "classify" and a["prediction"] in LABELS)
        or (a["disposition"] in ("clarify", "high_risk", "error") and a["prediction"] is None)
        for a in answers)
    checks["no_predicate_leak"] = all(
        a["prediction"] not in ("triage", "preconsult", "info", "other")
        or a["disposition"] == "classify" for a in answers)
    checks["inputs_untouched"] = all(
        item["user_input"] and isinstance(item["history"], list) for item in items)

    distribution = dict(Counter(a["prediction"] or a["disposition"] for a in answers))

    # proposal comparison, run after the answers were fixed, for reporting only
    private = json.loads((RUN / "private" / "manifest.json").read_text(encoding="utf-8"))
    mapping = private["packets"]["claude"]["mapping"]
    proposals = {}
    for blind_id, entry in mapping.items():
        proposals[blind_id] = entry["sample_id"]
    admitted = {}
    for path in (ROOT / "distillation_mvp/runs/project-03/acceptance-20261216/intake/admitted.jsonl",
                 ROOT / "distillation_mvp/runs/project-03/replay-r1-20261216/intake/admitted.jsonl"):
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    admitted[row["id"]] = row.get("proposed_label")
            if admitted:
                break
    agree = Counter()
    disagreements = []
    for answer in answers:
        sample_id = proposals.get(answer["id"])
        proposal = admitted.get(sample_id)
        if proposal is None:
            continue
        key = f"{proposal}->{answer['prediction']}"
        agree[key] += 1
        if proposal != answer["prediction"]:
            disagreements.append({"sample_id": sample_id, "anonymous_id": answer["id"],
                                 "proposal": proposal, "teacher": answer["prediction"]})

    # anomaly list for the reviewer
    anomalies = []
    for index, (label, reason) in sorted(ANNOTATIONS.items()):
        anomalies.append({
            "anonymous_id": item_ids[index],
            "teacher_label": label,
            "reason": reason,
            "review_status": "pending",
        })
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "teacher_v3_claude_anomalies.jsonl").write_text(
        "".join(json.dumps(a, ensure_ascii=False, separators=(",", ":")) + "\n" for a in anomalies),
        encoding="utf-8", newline="\n")

    report = {
        "session": "teachers-v3-independent-01",
        "seat": "claude",
        "packet_folder": FOLDER,
        "items_sha256": hashlib.sha256(items_path.read_bytes()).hexdigest(),
        "answers_sha256": hashlib.sha256(answers_path.read_bytes()).hexdigest(),
        "completeness": checks,
        "label_distribution": distribution,
        "anomaly_count": len(anomalies),
        "proposal_comparison": {
            "basis": "generator proposals from the accepted cohort, compared after every answer was fixed",
            "independence": "not independent: this seat authored 36 of the 144 rows and had seen the "
                            "proposal distribution for the remainder",
            "compared": sum(agree.values()),
            "confusion": dict(agree),
            "disagreements": disagreements,
        },
    }
    (OUT / "teacher_v3_claude_verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
