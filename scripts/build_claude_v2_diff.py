"""Produce the revision diff and the SHA-256 manifest for the Claude v2 revision.

    python scripts/build_claude_v2_diff.py

Writes:
  distillation_mvp/tasks/generation-v1/revisions/claude-v2/diff.md
  distillation_mvp/tasks/generation-v1/revisions/claude-v2/sha256.json
"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "distillation_mvp/tasks/generation-v1/revisions/claude-v2"
FIRST = ROOT / "distillation_mvp/tasks/generation-v1/output/claude"

REFERENCES = (
    "distillation_mvp/policy.json",
    "distillation_mvp/scenario_matrix.json",
    "distillation_mvp/p3_intake.py",
    "distillation_mvp/p3_guard.py",
    "distillation_mvp/p3_blind.py",
    "distillation_mvp/configs/p3_family_screen.json",
    "distillation_mvp/configs/p3_exclusions.json",
    "distillation_mvp/tasks/generation-v1/output/claude/quality.json",
    "distillation_mvp/tasks/generation-v1/output/claude/quality-part2.json",
)


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    log = rows(REV / "revision_log.jsonl")
    by_family = defaultdict(list)
    for row in log:
        by_family[row["family_id"]].append(row)

    lines = []
    lines.append("# Claude 侧首批候选修订差异（claude-v2）\n")
    lines.append("生成日期：2026-12-16 · 基线：`fba0e47` · 策略 `jev-mvp-f1f6-v1`\n")
    lines.append("**首批原始数据未被改动。** 本文件是 `output/claude/` 与 `revisions/claude-v2/` 的逐族对照。\n")
    lines.append("## 统计\n")
    lines.append("| 项 | 数量 |")
    lines.append("| --- | ---: |")
    lines.append(f"| 修订族 | {len(by_family)} |")
    lines.append(f"| 改写的行（含 Variant 1，理由见下） | {sum(1 for r in log if r['action'] == 'rewritten')} |")
    lines.append(f"| 修订后行数（本次更正集） | {sum(1 for _ in (REV / 'train-v1.jsonl').open(encoding='utf-8'))} |")
    lines.append("")
    lines.append("改写原因分两类：**情景漂移**（同族三变体讲的不是同一件业务事）与"
                 "**历史结构非法**（历史以用户轮结尾）。两者重叠时以漂移为主因，历史一并修正。\n")
    lines.append("## 逐族对照\n")
    for family_id in sorted(by_family):
        family = sorted(by_family[family_id], key=lambda row: row["variant"])
        head = family[0]
        lines.append(f"### {family_id} · {head['scenario']} · 提案 `{head['proposed_label']}`\n")
        for row in family:
            mark = "保留" if row["action"] == "kept" else "改写"
            lines.append(f"**Variant {row['variant']}（{mark}）** — {row['reason']}\n")
            if row["action"] == "rewritten":
                lines.append(f"- 原：{row['before']}")
                lines.append(f"- 新：{row['after']}")
                if row.get("history_before") != row.get("history_after"):
                    lines.append(f"- 原历史：{json.dumps(row.get('history_before'), ensure_ascii=False)}")
                    lines.append(f"- 新历史：{json.dumps(row.get('history_after'), ensure_ascii=False)}")
            else:
                lines.append(f"- {row['after']}")
            lines.append("")
    (REV / "diff.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    manifest = {
        "revision": "claude-r1",
        "generated_on": "2026-12-16",
        "git_base": "fba0e47",
        "branch": "CLN_jev",
        "policy_version": "jev-mvp-f1f6-v1",
        "revision_files": {
            name: {"rows": sum(1 for _ in (REV / name).open(encoding="utf-8")),
                   "sha256": sha256(REV / name)}
            for name in ("train-v1.jsonl", "review_queue.jsonl", "changes.jsonl", "revision_log.jsonl",
                     "provenance.json", "manifest.json", "diff.md")
        },
        "first_tranche_unchanged": {
            name: {"rows": sum(1 for _ in (FIRST / name).open(encoding="utf-8")),
                   "sha256": sha256(FIRST / name)}
            for name in ("train-v1-part1.jsonl", "train-v1-part2.jsonl", "review_queue.jsonl",
                         "hold/incomplete.jsonl", "clarify.jsonl", "high_risk.jsonl", "quality.json",
                         "quality-part2.json")
        },
        "reference_files": {name: sha256(ROOT / name) for name in REFERENCES if (ROOT / name).exists()},
        "generator_models": {"corrected_families": "MiniMax-M3",
                             "note": "Every variant of the 32 corrected families was regenerated "
                                     "under MiniMax-M3 so each family carries one truthful model."},
        "review_status": {"pending": sum(1 for _ in (REV / "review_queue.jsonl").open(encoding="utf-8"))},
    }
    (REV / "sha256.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8", newline="\n")
    print(json.dumps({
        "diff_md": (REV / "diff.md").relative_to(ROOT).as_posix(),
        "sha256_json": (REV / "sha256.json").relative_to(ROOT).as_posix(),
        "families": len(by_family),
        "actions": dict(Counter(row["action"] for row in log)),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
