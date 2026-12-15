"""Complete the four held semantic families of the Claude tranche.

The first tranche left four families with variant 1 only:
    mvp-p3claude25-01  triage      followup_rescan_dept_choice
    mvp-p3claude26-01  preconsult  followup_short_history
    mvp-p3claude27-01  info        followup_reschedule_admin
    mvp-p3claude28-01  other       followup_polite_out_of_scope

This script adds variant 2 and variant 3 for each, keeping the family_id, the
scenario, the disposition and the core user request, and rewriting the wording
rather than swapping synonyms. Existing candidate files are not modified: the
completed families are written to new files under the same delivery directory.

Provenance note: variant 1 of every family was authored by MiniMax-M3.1-Flash
in an earlier session; variants 2 and 3 are authored by MiniMax-M3 in the
current session. Project 03 requires one generator_model per semantic family,
so the completed families carry a composite label naming both versions. The
per-variant split is recorded in quality-part2.json and in the report.
"""

import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "distillation_mvp/tasks/generation-v1/output/claude"
HOLD = OUT / "hold/incomplete.jsonl"

POLICY_VERSION = "jev-mvp-f1f6-v1"
SOURCE = "claude_synthetic"
V1_MODEL = "MiniMax-M3.1-Flash"
V2_MODEL = "MiniMax-M3"
FAMILY_MODEL = "MiniMax-M3.1-Flash+MiniMax-M3"


def u(role, content):
    return {"role": role, "content": content}


# Variant 2 and 3 for each held family. Same core request, new wording.
NEW_VARIANTS = {
    "mvp-p3claude25-01": [
        {"user_input": "我妈上次做完检查，大夫说让她过一个月再来一趟。她现在自己记不清该挂哪个科，你们看是接着挂原来的那个科，还是重新挑一个？",
         "history": [], "context": {}, "tags": ["colloquial"]},
        {"user_input": "复查挂哪个科，我妈自己也不清楚，怕挂错了还得重新排",
         "history": [], "context": {}, "tags": ["colloquial", "ellipsis"]},
    ],
    "mvp-p3claude26-01": [
        {"user_input": "轻多了，昨天基本没感觉。",
         "history": [u("assistant", "复诊记录补充：跟上次比这次的情况怎么样？")],
         "context": {"stage": "preconsulting"}, "tags": ["ellipsis"]},
        {"user_input": "轻了不少，就是还没完全好利索。",
         "history": [u("assistant", "复诊记录补充：这次的症状和上次比有变化吗？")],
         "context": {"stage": "preconsulting"}, "tags": ["ellipsis", "colloquial"]},
    ],
    "mvp-p3claude27-01": [
        {"user_input": "我们之前约的复诊号，因为临时有事想改期，能不能挪到下周三去？如果规定不能改，是不是退了重约一个就可以？",
         "history": [], "context": {"stage": "registered"}, "tags": ["negation"]},
        {"user_input": "改期这个我不太懂，之前那个号要是不能改，能不能直接退掉重挂一个别的时段，我这边只有下周三有空",
         "history": [], "context": {"stage": "registered"}, "tags": ["negation", "colloquial"]},
    ],
    "mvp-p3claude28-01": [
        {"user_input": "打扰了啊，我陪我妈来复诊，她排队的时候让我顺便问问，你们这边附近有没有适合老人住的养老院？她想换个地方住一阵子",
         "history": [], "context": {}, "tags": ["colloquial"]},
        {"user_input": "不好意思，我今天陪我妈来复诊。她排队时让我帮忙打听一下，看你们这儿周边有没有老年公寓之类的可以推荐，我们想先了解了解情况",
         "history": [], "context": {}, "tags": ["colloquial"]},
    ],
}


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in data),
        encoding="utf-8", newline="\n",
    )


def review_row(row):
    return {
        "id": row["id"],
        "family_id": row["family_id"],
        "source": SOURCE,
        "generator_model": row["generator_model"],
        "policy_version": POLICY_VERSION,
        "user_input": row["user_input"],
        "history": row["history"],
        "context": row["context"],
        "proposed_label": row["proposal"],
        "tags": row["tags"],
        "review_status": "pending",
        "generation_batch": row["generation_batch"],
        "scenario": row["scenario"],
        "disposition": row["disposition"],
        "risk_trigger": None,
        "risk_review_status": "not_assessed",
    }


def stripped(text):
    return "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold()
        if not (char.isspace() or unicodedata.category(char).startswith("P"))
    )


def main():
    held = rows(HOLD)
    by_family = {row["family_id"]: row for row in held}
    if set(by_family) != set(NEW_VARIANTS):
        raise SystemExit(f"held families changed: {sorted(by_family)}")

    completed = []
    for family_id, variants in NEW_VARIANTS.items():
        head = by_family[family_id]
        family_rows = [{
            "id": f"{family_id}-1",
            "family_id": family_id,
            "generation_batch": head["generation_batch"],
            "generator_model": FAMILY_MODEL,
            "scenario": head["scenario"],
            "user_input": head["user_input"],
            "history": head["history"],
            "context": head["context"],
            "proposal": head["proposal"],
            "tags": head["tags"],
            "disposition": head["disposition"],
        }]
        for index, variant in enumerate(variants, 2):
            family_rows.append({
                "id": f"{family_id}-{index}",
                "family_id": family_id,
                "generation_batch": head["generation_batch"],
                "generator_model": FAMILY_MODEL,
                "scenario": head["scenario"],
                "user_input": variant["user_input"],
                "history": variant["history"],
                "context": variant["context"],
                "proposal": head["proposal"],
                "tags": variant["tags"],
                "disposition": head["disposition"],
            })
        completed.extend(family_rows)

    write_jsonl(OUT / "train-v1-part2.jsonl", completed)
    write_jsonl(OUT / "review_queue-part2.jsonl", [review_row(row) for row in completed])

    quality = {
        "completed_on": "2026-12-15",
        "git_base": "9d54261",
        "branch": "CLN_jev",
        "partition": "train-v1",
        "policy_version": POLICY_VERSION,
        "source": SOURCE,
        "generator_model": FAMILY_MODEL,
        "generator_model_variants": {
            "variant_1": V1_MODEL,
            "variant_2_and_3": V2_MODEL,
            "note": "Project 03 requires one generator_model per semantic family. These four "
                    "families were written across two sessions and two model versions, so the "
                    "family carries a composite label naming both. Variant 1 keeps the original "
                    "hold/incomplete.jsonl record under its own single-model label.",
        },
        "files": {
            name: {"rows": sum(1 for _ in (OUT / name).open(encoding="utf-8")),
                   "sha256": sha256(OUT / name)}
            for name in ("train-v1-part2.jsonl", "review_queue-part2.jsonl")
        },
        "families_completed": sorted(NEW_VARIANTS),
        "rows_added": 8,
        "rows_in_output": len(completed),
        "by_proposed_label": dict(Counter(row["proposal"] for row in completed)),
        "review_status": {"pending": len(completed)},
        "risk_trigger": None,
        "risk_review_status": "not_assessed",
        "coverage": {
            "short_replies": sum(1 for row in completed if len(stripped(row["user_input"])) <= 7),
            "multi_turn": sum(1 for row in completed if row["history"]),
            "tags": dict(Counter(tag for row in completed for tag in row["tags"])),
        },
        "note": "train-v1-part2.jsonl repeats variant 1 of the four held families with the "
                "composite family-level generator_model. Clean together with train-v1-part1.jsonl "
                "only; do not clean it together with hold/incomplete.jsonl, which holds the same "
                "variant 1 rows under the original label.",
    }
    (OUT / "quality-part2.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "families": len(NEW_VARIANTS),
        "rows_added": 8,
        "rows_in_part2": len(completed),
        "by_proposed_label": quality["by_proposed_label"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
