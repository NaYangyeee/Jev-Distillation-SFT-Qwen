"""Build a blind review sheet for the GPT-side Project 03 tranche.

The sheet is produced with the repository's own blinding function,
distillation_mvp.p3_providers.blind_request, so it carries the frozen
criteria and only the whitelisted state (user_input, history, context).
The generator proposal, the task card target and any teacher label are
never written to the sheet.

    python scripts/build_gpt_blind_review_sheet.py

Writes:
    distillation_mvp/runs/project-03/gpt-tranche-review/blind/criteria.json
    distillation_mvp/runs/project-03/gpt-tranche-review/blind/requests.jsonl
"""

import json
from pathlib import Path

from distillation_mvp.p3_providers import blind_request

ROOT = Path(__file__).resolve().parents[1]
GPT = ROOT / "distillation_mvp/tasks/generation-v1/output/gpt"
OUT = ROOT / "distillation_mvp/runs/project-03/gpt-tranche-review/blind"
POLICY_VERSION = "jev-mvp-f1f6-v1"


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def main():
    candidates = rows(GPT / "train-v1-part1.jsonl") + rows(GPT / "hold/incomplete.jsonl")
    OUT.mkdir(parents=True, exist_ok=True)
    requests = []
    criteria = None
    for row in candidates:
        view = blind_request({**row, "policy_version": POLICY_VERSION})
        criteria = criteria or {"instructions": view["instructions"], "criteria": view["criteria"]}
        requests.append({"sample_id": row["id"], "state": view["state"]})
    (OUT / "criteria.json").write_text(
        json.dumps(criteria, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    (OUT / "requests.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in requests),
        encoding="utf-8", newline="\n")
    print(json.dumps({
        "rows": len(requests),
        "families": len({row["family_id"] for row in candidates}),
        "blind_fields": ["user_input", "history", "context"],
        "excluded": ["proposal", "disposition", "generation_batch", "scenario", "tags", "generator_model"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
