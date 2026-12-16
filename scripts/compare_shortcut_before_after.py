"""Compare shortcut-learning indicators between the first tranche and the revision.

    python scripts/compare_shortcut_before_after.py

Reports the indicators that the revision could legitimately move, and the
ones it cannot, so the next-batch plan only lists what is actually left.
"""

import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_data_quality import (ADMIN_TERMS, HOSPITAL_TERMS, SYMPTOM_TERMS,
                                        conditional, keyword_table, rows, template_bias)  # noqa: E402

FIRST = ROOT / "distillation_mvp/tasks/generation-v1/output/claude"
REVISION = ROOT / "distillation_mvp/tasks/generation-v1/revisions/claude-v2"
LABELS = ("triage", "preconsult", "info", "other")
STOCK = ("该挂哪个科", "该看哪个科", "挂哪科", "挂哪个科")


def load(path):
    return rows(path)


def strip_text(value):
    return "".join(
        char for char in unicodedata.normalize("NFKC", value).casefold()
        if not (char.isspace() or unicodedata.category(char).startswith("P"))
    )


def indicators(data):
    out = {}
    out["rows"] = len(data)
    out["multi_turn_rows"] = sum(1 for row in data if row["history"])
    out["multi_turn_ratio"] = round(out["multi_turn_rows"] / len(data), 4)
    out["history_depth"] = dict(Counter(len(row["history"]) for row in data))

    triage = [row for row in data if row["proposal"] == "triage"]
    stock = [row["id"] for row in triage if any(phrase in row["user_input"] for phrase in STOCK)]
    out["triage_rows"] = len(triage)
    out["triage_stock_phrasing"] = len(stock)
    out["triage_stock_ratio"] = round(len(stock) / len(triage), 4)
    out["triage_stock_ids"] = stock

    other = [row for row in data if row["proposal"] == "other"]
    medical = [row["id"] for row in other
               if any(term in row["user_input"] for term in SYMPTOM_TERMS)
               or any(term in row["user_input"] for term in ("阑尾炎", "高血压", "血糖", "药", "指标", "化验"))]
    out["other_rows"] = len(other)
    out["other_with_medical_vocabulary"] = len(medical)
    out["other_with_medical_ids"] = medical

    info = [row for row in data if row["proposal"] == "info"]
    out["info_with_symptom_vocabulary"] = sum(
        1 for row in info if any(term in row["user_input"] for term in SYMPTOM_TERMS))
    out["triage_without_symptom_vocabulary"] = sum(
        1 for row in triage if not any(term in row["user_input"] for term in SYMPTOM_TERMS))
    out["info_without_admin_vocabulary"] = sum(
        1 for row in info if not any(term in row["user_input"] for term in ADMIN_TERMS))

    out["context_keys"] = dict(Counter(key for row in data for key in row["context"]))
    out["label_leak_keys"] = sorted({key for row in data for key in row["context"]
                                     if key in LABELS or key in ("active_task", "intent", "task", "label")})
    out["stage_by_proposal"] = {
        f"{stage}/{label}": count for (stage, label), count in
        sorted(Counter((row["context"].get("stage", "absent"), row["proposal"]) for row in data).items())}
    out["tags"] = dict(Counter(tag for row in data for tag in row["tags"]))
    out["keyword_symptom"] = keyword_table(data, SYMPTOM_TERMS)
    out["keyword_admin"] = keyword_table(data, ADMIN_TERMS)
    out["keyword_hospital"] = keyword_table(data, HOSPITAL_TERMS)
    out["template_bias"] = template_bias(data)
    return out


def main():
    first = load(FIRST / "train-v1-part1.jsonl") + load(FIRST / "train-v1-part2.jsonl")
    carried = load(FIRST / "train-v1-part2.jsonl")
    revision = load(REVISION / "train-v1.jsonl") + carried
    before, after = indicators(first), indicators(revision)

    rows_out = []
    for key in ("rows", "multi_turn_rows", "multi_turn_ratio", "triage_rows", "triage_stock_phrasing",
                "triage_stock_ratio", "other_rows", "other_with_medical_vocabulary",
                "info_with_symptom_vocabulary", "triage_without_symptom_vocabulary",
                "info_without_admin_vocabulary"):
        rows_out.append((key, before[key], after[key]))
    print(f"{'indicator':38s} {'before':>12s} {'after':>12s}")
    print("-" * 64)
    for key, b, a in rows_out:
        print(f"{key:38s} {str(b):>12s} {str(a):>12s}")
    print()
    print("history_depth before:", before["history_depth"], " after:", after["history_depth"])
    print("context keys after:", after["context_keys"], "| leak keys:", after["label_leak_keys"])
    print()
    print("tags before:", json.dumps(before["tags"], ensure_ascii=False))
    print("tags after: ", json.dumps(after["tags"], ensure_ascii=False))
    print()
    print("stage by proposal after:", json.dumps(after["stage_by_proposal"], ensure_ascii=False))
    print()
    print("symptom-keyword rate after:", json.dumps(after["keyword_symptom"], ensure_ascii=False))
    print("admin-keyword rate after:  ", json.dumps(after["keyword_admin"], ensure_ascii=False))
    print()
    print("other rows still carrying medical vocabulary:",
          after["other_with_medical_vocabulary"], "->", after["other_with_medical_ids"])
    print()
    print("triage rows still on stock phrasing:", after["triage_stock_phrasing"], "->",
          after["triage_stock_ids"])
    print()
    print("template bias after:",
          json.dumps({label: {"concentration": value["opening_concentration"],
                              "phrases": value["phrases_in_3_or_more_rows"]}
                      for label, value in after["template_bias"].items()}, ensure_ascii=False))

    out = ROOT / "distillation_mvp/reports/project03_20261215/shortcut_before_after.json"
    out.write_text(json.dumps({"before": before, "after": after}, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    print()
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
