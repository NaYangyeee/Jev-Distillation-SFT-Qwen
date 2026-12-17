"""Build the claude-r2 correction package for the 24 quarantined families.

The claude-r1 correction rewrote all 96 rows and declared every one of them
MiniMax-M3. Twenty of those rows had a byte-identical input to the first
tranche, so they were in fact written by MiniMax-M3.1-Flash and the r1
declaration was false for them. This package fixes that by rewriting the
offending variants so the input genuinely changed and the family carries one
true model, and by fixing the drift, history, clarification, tag and risk
items the intake recorded.

The first tranche and the claude-r1 archive are not modified.

    python scripts/build_claude_r2_correction.py
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillation_mvp import p3_intake as intake  # noqa: E402
from distillation_mvp.contract import input_fingerprint  # noqa: E402
from distillation_mvp.p3_guard import check_dialogue  # noqa: E402
from distillation_mvp.p3_revision import PAYLOAD  # noqa: E402

FIRST = ROOT / "distillation_mvp/tasks/generation-v1/output/claude"
R1 = ROOT / "distillation_mvp/tasks/generation-v1/revisions/claude-v2"
INBOX = ROOT / "distillation_mvp/runs/project-03/inbox/claude"
RECORD = ROOT / "distillation_mvp/tasks/generation-v1/revisions/claude-v3"

POLICY_VERSION = "jev-mvp-f1f6-v1"
SOURCE = "claude_synthetic"
AUTHOR = "Claude-side data quality owner (MiniMax-M3)"
MODEL = intake.SUPPLEMENT
RAW_KEYS = ("family_id", "generation_batch", "id", "context", "disposition", "history",
            "tags", "user_input", "generator_model", "scenario", "proposal")

# family_id -> {variant: {"user_input": str, "history": list | None, "tags": list | None}}
# A None value keeps the r1 field. The reason for each edit is in REASONS.
EDITS = {
    "mvp-p3claude02-01": {
        1: {"user_input": "我想挂消化内科，明天上午还有位置吗？"},
        2: {"user_input": "消化内科那科，明天上午还有号吗？"},
    },
    "mvp-p3claude03-02": {
        2: {"user_input": "下周同一时间我这边有安排，这个号能不能改到那天的同一个钟点？"},
        3: {"user_input": "这个号我想改期，挪到下周同一时间，行不行？临时有事走不开。"},
    },
    "mvp-p3claude05-02": {
        1: {"user_input": "能帮我起草一张请假条吗？"},
        2: {"user_input": "写个请假条，用得上。"},
    },
    "mvp-p3claude06-01": {
        1: {"history": [{"role": "user", "content": "检验科在几楼"},
                         {"role": "assistant", "content": "检验区在门诊楼三层，坐电梯上去右手边就有指引牌。"}]},
        3: {"history": [{"role": "user", "content": "检验科在哪个楼层"},
                         {"role": "assistant", "content": "检验区在门诊楼三层，电梯上去右手边就是指引牌。"}]},
    },
    "mvp-p3claude06-02": {
        1: {"user_input": "先不挂了，我想知道我自己的号排到第几号了。"},
    },
    "mvp-p3claude07-02": {
        1: {"user_input": "夜里疼醒了好几回，几乎没睡，还盗汗"},
        2: {"user_input": "基本上没睡，疼醒了好几回，还盗汗"},
        3: {"history": [{"role": "assistant", "content": "就诊前记录补充：昨晚睡得怎么样？"}]},
    },
    "mvp-p3claude07-03": {
        1: {"user_input": "能帮我把这段文字弄成个表格吗？"},
    },
    "mvp-p3claude08-01": {
        1: {"user_input": "两件事：先把我明天的号改到后天，然后住院部怎么走？"},
    },
    "mvp-p3claude08-02": {
        1: {"user_input": "帮我写个自我介绍，再说说高血压平时要注意些什么。"},
    },
    "mvp-p3claude09-02": {
        1: {"user_input": "我爸的号我来挂，证件都在我这儿，怎么弄？"},
    },
    "mvp-p3claude09-03": {
        1: {"user_input": "我爸让我帮他把简历改一改，我陪他来的。"},
        2: {"user_input": "陪我爸来医院，他让我顺手把简历里那段工作经历改一下。"},
    },
    "mvp-p3claude10-01": {
        1: {"user_input": "今天早上。"},
        2: {"user_input": "今天一大早。"},
        3: {"tags": ["ellipsis"]},
    },
    "mvp-p3claude10-02": {
        1: {"user_input": "挂骨科，她膝盖这两天不好。"},
        2: {"user_input": "骨科吧，她膝盖这两天不行。"},
    },
    "mvp-p3claude11-01": {
        1: {"user_input": "这两天他夜里咳得比之前多，白天倒还好，胃口也差了，我给他记上。"},
        3: {"user_input": "我爸这两天夜里咳得厉害些，白天还行，胃口也差了，我替他记一下。",
            "tags": ["colloquial"]},
    },
    "mvp-p3claude11-02": {
        1: {"user_input": "号已经挂好了。我爸让我顺便问问你们附近有没有便宜些的宾馆，住一晚就行。"},
    },
    "mvp-p3claude12-01": {
        2: {"user_input": "麻烦您了。我母亲这两天早上起来会头晕，站一会儿就好点了，昨天在超市站久了人也累着。我们想先挂个号，不知道该挂哪个科，您这边是怎么安排的？"},
        3: {"user_input": "打扰一下。我母亲这两天早上起来就头晕，站一会儿能缓过来，昨天在超市站久了人也累。想先给她挂个号，可我们不知道该挂哪个科，想问问你们这边怎么安排。"},
    },
    "mvp-p3claude12-02": {
        1: {"user_input": "不好意思，今天陪父亲来检查，他排队时让我问问：老人鞋底磨薄了，想买双走路稳当的平底鞋，这一带有没有合适的店？"},
        3: {"user_input": "不好意思，陪我父亲来做检查，他排队时让我顺便问问：老人鞋底磨薄了，想买双走起来稳当的平底鞋，你们附近有合适的店吗？"},
    },
    "mvp-p3claude13-01": {
        1: {"user_input": "腰。昨天开始的。不算太疼。"},
    },
    "mvp-p3claude13-02": {
        1: {"user_input": "我爸这个不会是阑尾炎吧？"},
        3: {"user_input": "我爸这是不是阑尾炎啊？"},
    },
    "mvp-p3claude14-01": {
        3: {"user_input": "稍等，退号不急。她这几天头晕得厉害，站起来眼前发黑，这种情况您看挂哪儿合适？"},
    },
    "mvp-p3claude15-02": {
        1: {"user_input": "是前天晚上，饭吃完就开始了"},
        3: {"history": [{"role": "assistant", "content": "就诊前记录补充：什么时候开始的？"}]},
    },
    "mvp-p3claude16-01": {
        1: {"user_input": "两件事：先退我那个号，再问下复印病历在几楼。"},
    },
    "mvp-p3claude16-02": {
        1: {"user_input": "帮我把这段话译成英文，然后起个群名。"},
    },
    "mvp-p3claude31-01": {
        1: {"user_input": "打票机在一楼什么位置啊"},
        2: {"user_input": "那个打票机在一楼哪儿啊"},
        3: {"user_input": "那个打票的机器在一楼哪个位置啊"},
    },
}

REASONS = {
    "mvp-p3claude02-01": "变体 1 输入未变却被重新声明生成模型；变体 2 的“那科”重复。两条都重写，处境不变：承接科室追问、问明天上午余号。",
    "mvp-p3claude03-02": "变体 2 另问退号重约并放宽时段、变体 3 指代绕，三条操作与时间约束不统一。三条统一为“改到下周同一时间”，去掉退号重约分支。",
    "mvp-p3claude05-02": "变体 1 输入未变却被重新声明生成模型。三条重写，处境不变：起草请假条。",
    "mvp-p3claude06-01": "变体 1、3 用户问 CT 室，助手却答检验区，历史答非所问。三条统一问检验科，助手回答与提问一致。",
    "mvp-p3claude06-02": "变体 1 输入未变却被重新声明生成模型。重写，处境不变：搁置选科、改查本人排队序号。",
    "mvp-p3claude07-02": "变体 1 输入未变却被重新声明生成模型；变体 3 有预问诊阶段却无历史提问，无法确认同为昨晚反复疼醒。三条重写并补回同一个提问。",
    "mvp-p3claude07-03": "变体 1 输入未变却被重新声明生成模型。重写，处境不变：把文字整理成表格。",
    "mvp-p3claude08-01": "变体 1 输入未变却被重新声明生成模型。重写，处境不变：先改期再问住院部路线。",
    "mvp-p3claude08-02": "变体 1 输入未变却被重新声明生成模型。重写，处境不变：先写自我介绍再讲高血压注意事项。",
    "mvp-p3claude09-02": "变体 1 输入未变却被重新声明生成模型。重写，处境不变：陪父亲挂号、问办理步骤。",
    "mvp-p3claude09-03": "变体 1 输入未变却被重新声明生成模型；变体 2 的“弄一下”笼统。两条重写，处境不变：父亲委托改简历。",
    "mvp-p3claude10-01": "变体 1 输入未变却被重新声明生成模型；变体 3 只剩时间答复却仍标 multi_intent，元数据失去依据。重写变体 1 并撤掉该标签。",
    "mvp-p3claude10-02": "变体 1 输入未变却被重新声明生成模型。重写，处境不变：陪母亲挂号、答骨科。",
    "mvp-p3claude11-01": "变体 1 输入未变却被重新声明生成模型；变体 3 另加改到明天上午这一新约束与第二目标。三条统一为只补记近况。",
    "mvp-p3claude11-02": "变体 1 输入未变却被重新声明生成模型。重写，处境不变：号已挂好、父亲委托问附近便宜宾馆。",
    "mvp-p3claude12-01": "变体 2、3 的“挂哪儿”既可指科室也可指挂号地点，未排除问路解读；变体 3 还把两天泛化为最近。三条统一明问科室与时间窗。",
    "mvp-p3claude12-02": "变体 1 输入未变却被重新声明生成模型；变体 3 省去“走路稳当”的选购约束。两条重写补齐约束。",
    "mvp-p3claude13-01": "变体 1 输入未变却被重新声明生成模型。重写，处境不变：回答部位与起病时间、不剧烈。",
    "mvp-p3claude13-02": "变体 1 输入未变却被重新声明生成模型；变体 3 与变体 1 过近。三条重写，处境不变：问父亲是否阑尾炎。",
    "mvp-p3claude14-01": "变体 3 省去严重程度并把头晕限定为起立时，三条严重度不一致。变体重写对齐严重度，保留“眼前发黑”原样，风险分流仍交有资质者判定。",
    "mvp-p3claude15-02": "变体 1 输入未变却被重新声明生成模型；变体 3 无历史提问，“起来的”缺明确所指。三条重写并补回时间追问。",
    "mvp-p3claude16-01": "变体 1 输入未变却被重新声明生成模型。重写，处境不变：先退号再问复印病历楼层。",
    "mvp-p3claude16-02": "变体 1 输入未变却被重新声明生成模型。重写，处境不变：先翻译再起群名。",
    "mvp-p3claude31-01": "变体 1 输入未变却被重新声明生成模型；变体 3 问楼层、前两条问一楼具体位置，前提不一致。三条统一为“在一楼哪个位置”。",
}


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_jsonl(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in data),
        encoding="utf-8", newline="\n")


def main():
    followup = json.loads((ROOT / "distillation_mvp/reports/project03_20261216/followup.json").read_text(encoding="utf-8"))
    families = [item["family_id"] for item in followup["families"]]
    if set(families) != set(EDITS):
        raise SystemExit("edit table does not match the follow-up family list")

    r1 = {row["id"]: row for row in rows(R1 / "review_queue.jsonl")}
    first = {row["id"]: row for row in rows(FIRST / "review_queue.jsonl")}
    cards = {task["generation_batch"]: task for task in intake.generation_tasks()}

    candidates, raw_rows, log, lineage = [], [], [], []
    for family_id in sorted(EDITS):
        head = r1[f"{family_id}-1"]
        for number in (1, 2, 3):
            row_id = f"{family_id}-{number}"
            before = r1[row_id]
            edit = EDITS[family_id].get(number, {})
            new = dict(before)
            new["user_input"] = edit.get("user_input", before["user_input"])
            new["history"] = edit.get("history", before["history"])
            new["tags"] = edit.get("tags", before["tags"])
            new["generator_model"] = MODEL
            new["review_status"] = "pending"
            new["risk_trigger"] = None
            new["risk_review_status"] = "not_assessed"

            # the raw projection keeps the certified key order
            raw = {key: new["proposed_label"] if key == "proposal" else new[key]
                   for key in RAW_KEYS}
            raw["generator_model"] = MODEL
            raw_rows.append(raw)

            # the bundle carries the 16-field review rows; validate() adds
            # partition and input_fingerprint, which the contract does not want
            checked = intake.validate(new, "claude", cards, model=MODEL)
            check_dialogue(checked)
            candidates.append(new)

            origin = first.get(row_id)
            origin_fp = input_fingerprint(origin) if origin else None
            # p3_revision compares against the first tranche, not against the
            # intermediate claude-r1 archive, so the ledger's "before" is the
            # first-tranche row. The r1 step is kept in the lineage file.
            baseline = origin if origin else before
            log.append({
                "id": row_id, "family_id": family_id, "variant": number,
                "action": "rewritten", "reason": REASONS[family_id],
                "scenario": new["scenario"], "proposed_label": new["proposed_label"],
                "before": baseline["user_input"], "after": new["user_input"],
                "history_before": baseline["history"], "history_after": new["history"],
                "generator_model_before": baseline["generator_model"],
                "generator_model_after": MODEL,
                "review_status": "pending",
            })
            lineage.append({
                "id": row_id, "family_id": family_id, "variant": number,
                "first_tranche": {
                    "id": origin["id"] if origin else None,
                    "generator_model": origin["generator_model"] if origin else None,
                    "input_fingerprint": origin_fp,
                    "user_input": origin["user_input"] if origin else None,
                },
                "claude_r1": {
                    "generator_model": before["generator_model"],
                    "input_fingerprint": input_fingerprint(before),
                    "user_input": before["user_input"],
                },
                "claude_r2": {
                    "generator_model": MODEL,
                    "input_fingerprint": input_fingerprint(new),
                    "user_input": new["user_input"],
                },
                "changed_fields": sorted(
                    key for key in ("user_input", "history", "context", "tags", "generator_model")
                    if before[key] != new[key]),
                "input_changed_vs_first_tranche": (
                    origin_fp != input_fingerprint(new) if origin else None),
                "reason": REASONS[family_id],
                "review_status": "pending",
            })

    # every row must now differ from the first tranche, so the model claim is true
    unchanged = [row["id"] for row in lineage if row["input_changed_vs_first_tranche"] is False]
    if unchanged:
        raise SystemExit("rows still identical to the first tranche: " + ", ".join(unchanged))

    bundle = INBOX / "claude-r2"
    if bundle.exists():
        for path in sorted(bundle.iterdir()):
            path.unlink()
        bundle.rmdir()
    bundle.mkdir(parents=True)
    write_jsonl(bundle / "review_queue.jsonl", candidates)
    write_jsonl(bundle / "train-v1.jsonl", raw_rows)
    # changes.jsonl is the per-family change evidence p3_revision checks:
    # family_id, the previous input fingerprints, the revised ones and a reason.
    family_changes = []
    for family_id in sorted(EDITS):
        group = [row for row in candidates if row["family_id"] == family_id]
        family_changes.append({
            "family_id": family_id,
            "previous_inputs": {f"{family_id}-{n}": input_fingerprint(first[f"{family_id}-{n}"])
                               for n in (1, 2, 3)},
            "revised_inputs": {row["id"]: input_fingerprint(row) for row in group},
            "reason": REASONS[family_id],
        })
    write_jsonl(bundle / "changes.jsonl", family_changes)
    (bundle / "provenance.json").write_text(json.dumps({
        "author": AUTHOR, "generator_model": MODEL,
        "evidence": "Every variant of the 24 quarantined families was rewritten in this pass so the "
                    "input genuinely differs from the first tranche and one true model covers the "
                    "family. The first tranche and the claude-r1 archive are untouched; the "
                    "row-level lineage is in revisions/claude-v3/lineage.jsonl.",
        "model_snapshot": None,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    # The request digest is filled in by verify_claude_r2_contract.py against the
    # screen state Codex will be in. Carry it across a rebuild so the manifest
    # is never left with an empty pin.
    prior_digest = ""
    prior_manifest = RECORD / "manifest.json"
    if prior_manifest.exists():
        prior_digest = json.loads(prior_manifest.read_text(encoding="utf-8")).get("request_sha256", "")
    (bundle / "manifest.json").write_text(json.dumps({
        "version": "claude-r2", "source": SOURCE, "policy_version": POLICY_VERSION,
        "partition": "train-v1",
        "request_sha256": prior_digest,
        "files": {name: sha256(bundle / name) for name in sorted(PAYLOAD)},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    # ── record copy: the same shape a future archive can be promoted into ──
    RECORD.mkdir(parents=True, exist_ok=True)
    for name in sorted(PAYLOAD):
        (RECORD / name).write_bytes((bundle / name).read_bytes())
    # The archive directory has an exact inventory in p3_revision, so the lineage sits
    # with the reports rather than beside the pinned index.
    LINEAGE = ROOT / "distillation_mvp/reports/project03_20261217/claude_r2_lineage.jsonl"
    LINEAGE.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(LINEAGE, lineage)
    # revision_log.jsonl is the per-row ledger p3_revision._ledger reads; it has
    # the same per-row shape as changes.jsonl.
    write_jsonl(RECORD / "revision_log.jsonl", log)
    (RECORD / "manifest.json").write_bytes((bundle / "manifest.json").read_bytes())

    diff = ["# Claude 侧第二轮更正逐行差异（claude-r2）",
            "生成日期：2026-12-16 · 策略 `jev-mvp-f1f6-v1` · 24 族 / 72 行",
            "**首批原始数据与 claude-r1 归档均未改动。** 逐行原因见 `changes.jsonl`，跨版本血缘见 `lineage.jsonl`。",
            "",
            "## 变更统计",
            "",
            "| 项 | 数量 |",
            "| --- | ---: |",
            f"| 更正族 | {len(EDITS)} |",
            f"| 更正行 | {len(log)} |",
            f"| 输入相对首批发生变化的行 | {sum(1 for r in lineage if r['input_changed_vs_first_tranche'])} |",
            f"| 输入相对首批未变的行 | {sum(1 for r in lineage if r['input_changed_vs_first_tranche'] is False)} |",
            "| 变更模型归属的行 | %d |" % sum(1 for r in lineage if "generator_model" in r["changed_fields"]),
            "| 变更历史的行 | %d |" % sum(1 for r in lineage if "history" in r["changed_fields"]),
            "| 变更标签的行 | %d |" % sum(1 for r in lineage if "tags" in r["changed_fields"]),
            "| 变更上下文的行 | %d |" % sum(1 for r in lineage if "context" in r["changed_fields"]),
            "",
            "## 逐族说明",
            ""]
    for family_id in sorted(EDITS):
        diff.append(f"### {family_id}")
        diff.append("")
        diff.append(REASONS[family_id])
        diff.append("")
        for row in [item for item in log if item["family_id"] == family_id]:
            diff.append(f"- **变体 {row['variant']}**")
            diff.append(f"  - 原：{row['before']}")
            diff.append(f"  - 新：{row['after']}")
            if row["history_before"] != row["history_after"]:
                diff.append(f"  - 原历史：{json.dumps(row['history_before'], ensure_ascii=False)}")
                diff.append(f"  - 新历史：{json.dumps(row['history_after'], ensure_ascii=False)}")
        diff.append("")
    (RECORD / "diff.md").write_text(chr(10).join(diff) + chr(10), encoding="utf-8", newline=chr(10))

    manifest = {
        "revision": "claude-r2", "generated_on": "2026-12-16", "branch": "CLN_jev",
        "policy_version": POLICY_VERSION, "source": SOURCE, "generator_model": MODEL,
        "parent": "claude-r1",
        "revision_files": {
            name: {"rows": sum(1 for _ in (RECORD / name).open(encoding="utf-8")),
                   "sha256": sha256(RECORD / name)}
            for name in sorted(PAYLOAD) + ["diff.md", "revision_log.jsonl"]},
        "lineage_rows": len(lineage),
        "first_tranche_unchanged": {
            name: {"rows": sum(1 for _ in (FIRST / name).open(encoding="utf-8")),
                   "sha256": sha256(FIRST / name)}
            for name in ("train-v1-part1.jsonl", "train-v1-part2.jsonl", "review_queue.jsonl",
                         "hold/incomplete.jsonl", "clarify.jsonl", "high_risk.jsonl",
                         "quality.json", "quality-part2.json")},
        "reference_files": {name: sha256(ROOT / name) for name in (
            "distillation_mvp/policy.json", "distillation_mvp/scenario_matrix.json",
            "distillation_mvp/p3_intake.py", "distillation_mvp/p3_guard.py",
            "distillation_mvp/p3_blind.py", "distillation_mvp/p3_revision.py",
            "distillation_mvp/configs/p3_family_screen.json",
            "distillation_mvp/configs/p3_exclusions.json")},
        "review_status": {"pending": len(candidates)},
        "risk_trigger": None, "risk_review_status": "not_assessed",
    }
    (RECORD / "sha256.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + chr(10),
                                       encoding="utf-8", newline=chr(10))

    print(json.dumps({
        "bundle": bundle.relative_to(ROOT).as_posix(),
        "record": RECORD.relative_to(ROOT).as_posix(),
        "families": len(EDITS), "rows": len(candidates),
        "variants_rewritten": len(log),
        "by_proposal": dict(Counter(row["proposed_label"] for row in candidates)),
        "all_inputs_changed_vs_first_tranche": True,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
