"""Data quality audit for the JEV Project 03 candidate tranches.

Usage:
    python scripts/audit_data_quality.py --scope claude
    python scripts/audit_data_quality.py --scope joint

Scope "claude" reports the shortcut analysis for the Claude-side tranche.
Scope "joint" reports the unified cross-source statistics that Codex needs in
order to run the same audit on the GPT side.

Statistic definitions live in the module header so both sides share them.
"""

import argparse
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "distillation_mvp/tasks/generation-v1/output/claude"
GPT = ROOT / "distillation_mvp/tasks/generation-v1/output/gpt"
POOL = ROOT / "distillation_mvp/candidates/validated.jsonl"
E1 = ROOT / "distillation_mvp/data/E1/train.jsonl"

# ── unified statistic definitions ────────────────────────────────────────────
# row                : one candidate record
# family             : one semantic family, identified by family_id; the unit of
#                      duplication control and of the 3-variant completeness rule
# scenario           : the business situation of a family; a family owns exactly one
# short_reply        : user_input whose punctuation- and whitespace-stripped form
#                      is at most 7 characters
# multi_turn         : a row whose history is non-empty
# history_depth      : number of messages in history
# stage              : context.stage when present, otherwise "absent"
# cross_source_dup   : character 2-4 gram TF-IDF cosine at or above 0.80 against
#                      any row of a different source (threshold taken from the
#                      GPT tranche report so both sides measure the same thing)
#
# Labels are the generator's proposal. They are a coverage signal only and are
# never treated as ground truth.

SYMPTOM_TERMS = (
    "疼", "痛", "痒", "麻", "肿", "晕", "咳", "恶心", "想吐", "吐了", "拉肚子", "发烧", "发热",
    "闷", "喘", "响", "出血", "流血", "感冒", "失眠", "睡不好", "睡不着", "胃口", "没力气",
    "乏力", "抽筋", "麻木", "出汗", "盗汗", "耳鸣", "听不清", "看不清", "眼前发黑", "掉皮",
    "脱皮", "红疹", "疙瘩", "拉了", "便秘", "腹泻", "瘦了", "胖了", "掉秤", "不舒服", "症状",
    "发冷", "打摆子", "心里慌", "心慌", "手抖", "抖得", "嗓子", "耳朵", "眼睛", "腰", "膝盖",
    "脖子", "肚子", "脑袋", "后背", "腿", "脚", "手腕", "肩膀", "屁股",
)
ADMIN_TERMS = (
    "挂号", "退号", "改号", "改约", "改签", "预约", "窗口", "自助机", "缴费", "交费", "收费",
    "票据", "发票", "打印", "报告", "单子", "病历", "住院部", "门诊楼", "电梯", "停车场",
    "停车", "导医", "医保", "身份证", "复印", "取药", "药房", "排队", "叫号", "报到", "签到",
    "换号", "查号", "几楼", "哪一层", "在哪儿", "在哪", "带什么", "要带", "联", "收据",
)
HOSPITAL_TERMS = (
    "医院", "咱们医院", "这医院", "院内", "门诊楼", "住院部", "自助机", "窗口", "导医", "挂号处",
)


def strip_text(value):
    return "".join(
        char for char in unicodedata.normalize("NFKC", value).casefold()
        if not (char.isspace() or unicodedata.category(char).startswith("P"))
    )


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def e1_inputs():
    output = []
    for row in rows(E1):
        try:
            payload = json.loads(row["messages"][1]["content"])
        except (KeyError, TypeError, json.JSONDecodeError):
            continue
        output.append({"id": row["id"], "user_input": payload.get("user_input", ""),
                       "history": payload.get("history", [])})
    return output


# ── character n-gram TF-IDF cosine ───────────────────────────────────────────
def ngrams(text, low=2, high=4):
    value = strip_text(text)
    out = set()
    for size in range(low, high + 1):
        for index in range(len(value) - size + 1):
            out.add(value[index:index + size])
    return out


def cosine_matrix(targets, references, threshold):
    """Cosine over TF-IDF weighted character n-grams of the current turn."""
    docs = [ngrams(text) for text in targets] + [ngrams(text) for text in references]
    total = len(docs)
    document_frequency = Counter()
    for doc in docs:
        document_frequency.update(doc)
    idf = {term: math.log((total + 1) / (document_frequency[term] + 1)) + 1.0
           for term in document_frequency}
    vectors = []
    for doc in docs:
        vector = {}
        for term in doc:
            vector[term] = (1.0 + 0.0) * idf[term]
        vectors.append(vector)
    target_vectors, reference_vectors = vectors[:len(targets)], vectors[len(targets):]
    hits = []
    for index, left in enumerate(target_vectors):
        best, best_index = 0.0, -1
        for other_index, right in enumerate(reference_vectors):
            if len(left) > len(right):
                small, large = right, left
            else:
                small, large = left, right
            shared = set(small) & set(large)
            if not shared:
                continue
            dot = sum(small[term] * large[term] for term in shared)
            norm_left = math.sqrt(sum(value * value for value in left.values()))
            norm_right = math.sqrt(sum(value * value for value in right.values()))
            if not norm_left or not norm_right:
                continue
            score = dot / (norm_left * norm_right)
            if score > best:
                best, best_index = score, other_index
        if best >= threshold:
            hits.append({"index": index, "reference_index": best_index, "cosine": round(best, 4)})
    return hits


# ── reporting helpers ────────────────────────────────────────────────────────
def conditional(rows_, key, labels):
    table = defaultdict(Counter)
    for row in rows_:
        table[key(row)][row["proposal"]] += 1
    result = {}
    for bucket, counts in table.items():
        total = sum(counts.values())
        result[str(bucket)] = {
            "rows": total,
            "by_label": dict(counts),
            "share": {label: round(counts[label] / total, 4) for label in labels if counts[label]},
        }
    return result


def term_hits(text, terms):
    return [term for term in terms if term in text]


def keyword_table(rows_, terms):
    table = defaultdict(lambda: {"hits": 0, "rows": 0})
    for row in rows_:
        label = row["proposal"]
        table[label]["rows"] += 1
        if term_hits(row["user_input"], terms):
            table[label]["hits"] += 1
    return {
        label: {"rows": values["rows"], "with_term": values["hits"],
                "rate": round(values["hits"] / values["rows"], 4) if values["rows"] else 0.0}
        for label, values in sorted(table.items())
    }


def template_bias(rows_, top=6):
    """How concentrated the opening wording of a class is, and the shared phrases."""
    report = {}
    for label in sorted({row["proposal"] for row in rows_ if row["proposal"]}):
        group = [row for row in rows_ if row["proposal"] == label]
        openings = Counter()
        for row in group:
            text = row["user_input"].strip()
            openings[text[:4]] += 1
        repeated = {opening: count for opening, count in openings.most_common(top) if count > 1}
        phrases = Counter()
        for row in group:
            text = strip_text(row["user_input"])
            for size in (5, 6, 7):
                for index in range(len(text) - size + 1):
                    phrases[text[index:index + size]] += 1
        shared = [phrase for phrase, count in phrases.most_common(40) if count >= 3]
        report[label] = {
            "rows": len(group),
            "repeated_openings": repeated,
            "opening_concentration": round(sum(repeated.values()) / len(group), 4) if group else 0.0,
            "phrases_in_3_or_more_rows": shared[:12],
        }
    return report


def claude_rows():
    part1 = rows(OUT / "train-v1-part1.jsonl")
    part2 = rows(OUT / "train-v1-part2.jsonl")
    return part1 + part2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("claude", "joint"), default="claude")
    args = parser.parse_args()

    claude = claude_rows()
    gpt = rows(GPT / "train-v1-part1.jsonl")
    gpt_hold = rows(GPT / "hold/incomplete.jsonl")
    pool = rows(POOL)
    e1 = e1_inputs()
    labels = ("triage", "preconsult", "info", "other")

    report = {"scope": args.scope, "policy_version": "jev-mvp-f1f6-v1"}

    # ── shortcut analysis on the Claude side ──
    report["shortcut_claude"] = {
        "rows": len(claude),
        "history_presence": conditional(claude, lambda row: bool(row["history"]), labels),
        "stage_vs_label": conditional(claude, lambda row: row["context"].get("stage", "absent"), labels),
        "symptom_terms": keyword_table(claude, SYMPTOM_TERMS),
        "admin_terms": keyword_table(claude, ADMIN_TERMS),
        "hospital_terms": keyword_table(claude, HOSPITAL_TERMS),
        "context_keys": dict(Counter(
            key for row in claude for key in row["context"])),
        "label_field_present_in_context": sorted({
            key for row in claude for key in row["context"]
            if key in labels or key in ("active_task", "intent", "task", "label")}),
    }
    report["template_bias_claude"] = template_bias(claude)

    # ── unified cross-source statistics ──
    def stats(rows_, label_of):
        families = Counter(row["family_id"] for row in rows_)
        return {
            "rows": len(rows_),
            "families": len(families),
            "scenarios": len({row.get("scenario") for row in rows_}),
            "family_sizes": dict(Counter(families.values())),
            "multi_turn_rows": sum(1 for row in rows_ if row["history"]),
            "multi_turn_ratio": round(sum(1 for row in rows_ if row["history"]) / len(rows_), 4),
            "history_depth": dict(Counter(len(row["history"]) for row in rows_)),
            "short_replies": sum(1 for row in rows_
                                 if len(strip_text(row["user_input"])) <= 7),
            "stage": dict(Counter(row["context"].get("stage", "absent") for row in rows_)),
            "by_label": dict(Counter(label_of(row) for row in rows_)),
        }

    report["stats"] = {
        "claude_tranche": stats(claude, lambda row: row["proposal"]),
        "gpt_tranche": stats(gpt + gpt_hold, lambda row: row["proposal"]),
        "candidate_pool_1200": stats(pool, lambda row: row["proposal"]),
    }

    # ── cross-source duplication ──
    references = (
        [row["user_input"] for row in pool] +
        [row["user_input"] for row in e1] +
        [row["user_input"] for row in gpt + gpt_hold]
    )
    targets = [row["user_input"] for row in claude]
    hits = cosine_matrix(targets, references, 0.80)
    report["cross_source_duplication"] = {
        "threshold": 0.80,
        "compared_against": {"candidate_pool": len(pool), "e1_train": len(e1),
                              "gpt_tranche": len(gpt) + len(gpt_hold)},
        "claude_rows_over_threshold": len(hits),
        "claude_rows_compared": len(targets),
        "highest_hits": hits[:10],
    }

    # ── divergence and pending review ──
    report["pending_review"] = {
        "claude_review_status": dict(Counter(
            row["review_status"] for row in rows(OUT / "review_queue.jsonl"))),
        "claude_review_status_part2": dict(Counter(
            row["review_status"] for row in rows(OUT / "review_queue-part2.jsonl"))),
        "clarify_queue": len(rows(OUT / "clarify.jsonl")),
        "high_risk_queue": len(rows(OUT / "high_risk.jsonl")),
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
