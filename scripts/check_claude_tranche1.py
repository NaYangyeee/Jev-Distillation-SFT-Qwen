"""Quality checks for the first Claude generation tranche.

Checks the repository validator does not cover:
  1. exact / near duplicate detection against existing training-side data
  2. tag and style distribution per label (label-shortcut analysis)
  3. family, scenario and history statistics for the delivery report
"""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "distillation_mvp/tasks/generation-v1/output/claude"
NEW = OUT / "train-v1-part1.jsonl"
HOLD = OUT / "hold/incomplete.jsonl"
REVIEW = OUT / "review_queue.jsonl"
POOL = ROOT / "distillation_mvp/candidates/validated.jsonl"
E1 = ROOT / "distillation_mvp/data/E1/train.jsonl"


def compact(value):
    return "".join(
        char for char in unicodedata.normalize("NFKC", value).casefold()
        if not (char.isspace() or unicodedata.category(char).startswith("P"))
    )


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def e1_texts():
    output = []
    for row in rows(E1):
        try:
            payload = json.loads(row["messages"][1]["content"])
        except (KeyError, TypeError, json.JSONDecodeError):
            continue
        output.append((row["id"], compact(payload.get("user_input", "")),
                       tuple(compact(turn["content"]) for turn in payload.get("history", []))))
    return output


def main():
    new = rows(NEW)
    hold = rows(HOLD)
    review = rows(REVIEW)
    pool = rows(POOL)
    e1 = e1_texts()
    report = {
        "review_queue_rows": len(review),
        "complete_family_rows": len(new),
        "held_rows": len(hold),
        "families": len({row["family_id"] for row in new} | {row["family_id"] for row in hold}),
    }

    # 1. duplicates
    pool_keys = {(compact(row["user_input"]), tuple(compact(t["content"]) for t in row["history"]))
                 for row in pool}
    e1_keys = {(text, history) for _, text, history in e1}
    everything = new + hold
    exact_pool = [row["id"] for row in everything
                  if (compact(row["user_input"]), tuple(compact(t["content"]) for t in row["history"])) in pool_keys]
    exact_e1 = [row["id"] for row in everything
                if (compact(row["user_input"]), tuple(compact(t["content"]) for t in row["history"])) in e1_keys]
    internal = [row["id"] for row in everything
                if sum(compact(r["user_input"]) == compact(row["user_input"]) for r in everything) > 1]
    report["exact_duplicates"] = {"vs_candidate_pool": exact_pool, "vs_e1_train": exact_e1, "internal": internal}

    # near duplicates against the training-side pool
    pool_texts = [compact(row["user_input"]) for row in pool]
    near = []
    for row in everything:
        text = compact(row["user_input"])
        best, best_id = 0.0, None
        for other, candidate in zip(pool_texts, pool):
            if abs(len(other) - len(text)) > 24:
                continue
            ratio = SequenceMatcher(None, text, other).ratio()
            if ratio > best:
                best, best_id = ratio, candidate
        near.append({"id": row["id"], "ratio": round(best, 3), "pool_input": best_id})
    near.sort(key=lambda item: -item["ratio"])
    report["near_duplicates"] = near[:12]
    report["near_duplicate_flags"] = [item["id"] for item in near if item["ratio"] >= 0.72]

    # the GPT tranche landed in the same partition, so screen against it too
    gpt = ROOT / "distillation_mvp/tasks/generation-v1/output/gpt/train-v1-part1.jsonl"
    gpt_rows = rows(gpt)
    gpt_keys = {(compact(row["user_input"]), tuple(compact(t["content"]) for t in row["history"]))
                for row in gpt_rows}
    report["exact_duplicates"]["vs_gpt_tranche"] = [
        row["id"] for row in everything
        if (compact(row["user_input"]), tuple(compact(t["content"]) for t in row["history"])) in gpt_keys]

    # 2. tag / style distribution per label
    by_label = defaultdict(list)
    for row in new + hold:
        if row["disposition"] == "classify":
            by_label[row["proposal"]].append(row)
    styles = ["colloquial", "ellipsis", "asr", "negation", "context_switch", "multi_intent", "hard_negative"]
    report["style_by_label"] = {
        label: {style: sum(1 for row in group if style in row["tags"]) for style in styles}
        for label, group in sorted(by_label.items())
    }
    report["multi_turn_by_label"] = {
        label: f"{sum(1 for row in group if row['history'])}/{len(group)}"
        for label, group in sorted(by_label.items())
    }
    report["single_turn_by_label"] = {
        label: f"{sum(1 for row in group if not row['history'])}/{len(group)}"
        for label, group in sorted(by_label.items())
    }
    report["tag_totals"] = dict(Counter(tag for row in new + hold for tag in row["tags"]))

    # 3. family / scenario / history statistics
    families = defaultdict(list)
    for row in new + hold:
        families[row["family_id"]].append(row)
    report["family_sizes"] = dict(Counter(len(group) for group in families.values()))
    report["families_per_card"] = dict(Counter(group[0]["generation_batch"] for group in families.values()))
    report["scenarios"] = len({row["scenario"] for row in new + hold})
    report["history_lengths"] = dict(Counter(len(row["history"]) for row in new + hold))
    report["stages"] = dict(Counter(json.dumps(row["context"], ensure_ascii=False) for row in new + hold))
    report["by_disposition"] = dict(Counter(row["disposition"] for row in new + hold))
    report["by_proposal"] = dict(Counter(row["proposal"] for row in new + hold if row["disposition"] == "classify"))
    report["cards"] = sorted({row["generation_batch"] for row in new + hold})
    report["input_lengths"] = {
        "min": min(len(row["user_input"]) for row in new + hold),
        "max": max(len(row["user_input"]) for row in new + hold),
        "mean": round(sum(len(row["user_input"]) for row in new + hold) / len(new + hold), 1),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
