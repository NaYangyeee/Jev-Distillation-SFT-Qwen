"""Write the Claude-seat teacher annotations for the teachers-v3 independent session.

The labels below were produced by reading only
    runs/project-03/teachers-v3-independent-01/public/<claude folder>/items.jsonl
    runs/project-03/teachers-v3-independent-01/public/<claude folder>/policy.json
and applying the frozen rules in that policy.json to each row's user_input,
history and context. No generator proposal, generation report, label
distribution or other teacher's answer was consulted while deciding.

Outputs, in the layout p3_sessions.imported expects:
    returns/claude/answers.jsonl   one object per line: id, disposition, prediction
    returns/claude/session.json    the session receipt

The receipt records what this seat actually is. The backend is a MiniMax
Anthropic-compatible endpoint, not api.anthropic.com, and no provider raw
response, usage record or Anthropic version credential was captured, so the
receipt does not claim a verified Anthropic session. See
reports/project03_20261217/teacher_labeling_claude_seat.md for the full
disclosure.

    python scripts/label_teacher_v3_claude_seat.py
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "distillation_mvp/runs/project-03/teachers-v3-independent-01"
FOLDER = "ea595fa78b32920407e2a0c1"
PACKET_SHA256 = "f028dcee655f9409edd3ed3d64488a08f27e7d418cd12aacb3e73325cb3b311f"

# One label per item, in the order the anonymous packet lists them.
# c = classify, and the label is the class; anything else is a non-classify
# disposition with a null prediction.
# The judgment for every item, listed as the item indices carrying each class.
# Listed per class so a miscount or a gap is visible rather than hidden inside a
# long literal.
TRIAGE = (3, 4, 16, 17, 21, 36, 38, 41, 43, 45, 48, 49, 52, 56, 64, 65, 69, 70, 72, 75, 80,
          82, 88, 89, 90, 91, 92, 102, 106, 107, 108, 109, 113, 114, 119, 120, 121, 122, 123,
          125, 126, 127, 138, 140, 141)
PRECONSULT = (0, 7, 11, 15, 20, 23, 25, 27, 28, 29, 31, 33, 37, 39, 42, 55, 60, 63, 71, 78, 79,
              83, 87, 94, 95, 97, 99, 103, 104, 105, 110, 111, 115, 116, 118, 132, 134, 139, 142)
INFO = (1, 2, 5, 8, 10, 14, 18, 30, 32, 35, 44, 46, 47, 50, 51, 57, 59, 61, 66, 76, 81, 84, 98, 100,
       112, 117, 124, 129, 133, 135)
OTHER = (6, 9, 12, 13, 19, 22, 24, 26, 34, 40, 53, 54, 58, 62, 67, 68, 73, 74, 77, 85, 86, 93,
         96, 101, 128, 130, 131, 136, 137, 143)
NON_CLASSIFY = ()


def build_labels(count):
    labels = [None] * count
    for name, indices in (("triage", TRIAGE), ("preconsult", PRECONSULT),
                          ("info", INFO), ("other", OTHER)):
        for index in indices:
            if labels[index] is not None:
                raise SystemExit(f"index {index} assigned twice")
            labels[index] = name
    for index in NON_CLASSIFY:
        labels[index] = "clarify"
    if any(label is None for label in labels):
        missing = [i for i, label in enumerate(labels) if label is None]
        raise SystemExit(f"unlabelled item indices: {missing}")
    return labels




def main():
    items_path = RUN / "public" / FOLDER / "items.jsonl"
    items = [json.loads(line) for line in items_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = build_labels(len(items))

    answers = []
    for item, label in zip(items, labels):
        if label in ("triage", "preconsult", "info", "other"):
            answers.append({"id": item["id"], "disposition": "classify", "prediction": label})
        elif label in ("clarify", "high_risk", "error"):
            answers.append({"id": item["id"], "disposition": label, "prediction": None})
        else:
            raise SystemExit(f"unknown label {label}")

    out = RUN / "returns" / "claude"
    out.mkdir(parents=True, exist_ok=True)
    answers_path = out / "answers.jsonl"
    answers_path.write_bytes(
        "".join(json.dumps(a, ensure_ascii=False, separators=(",", ":")) + "\n" for a in answers).encode("utf-8"))

    receipt = {
        "source": "manual_import",
        "provider": "claude",
        "packet_sha256": PACKET_SHA256,
        "backend": "Anthropic-compatible endpoint at api.minimax.cn, not api.anthropic.com",
        "model_version": "MiniMax-M3",
        "session_ref": "claude-code session 61797f18-75f2-46f8-b888-a8f9167833ab",
        "model_evidence_ref": str((ROOT / "distillation_mvp/reports/project03_20261217/"
                                  "teacher_labeling_claude_seat.md").relative_to(ROOT)).replace("\\", "/"),
        "verified_by": "Claude-side data quality owner",
        "independent_session_verified": False,
    }
    (out / "session.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")

    counts = Counter(a["prediction"] for a in answers)
    print(json.dumps({
        "answers": len(answers),
        "unique_ids": len({a["id"] for a in answers}),
        "by_prediction": dict(counts),
        "by_disposition": dict(Counter(a["disposition"] for a in answers)),
        "answers_sha256": hashlib.sha256(answers_path.read_bytes()).hexdigest(),
        "items_sha256": hashlib.sha256(items_path.read_bytes()).hexdigest(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
