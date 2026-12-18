"""Build the pseudo-label distillation dataset for the distill branch.

Purpose: distil JEV's intent recognition into Qwen3-4B by training on
pseudo-labels. This branch deliberately carries no three-teacher annotation;
the labels used for the new rows are the generator proposals, which are
pseudo-labels and are recorded as such.

Composition, reusing everything that already exists:
  E1 train 999   byte-identical, teacher_pseudo / jev_live   (real JEV live labels)
  E1 dev    9     byte-identical
  new     216     generator_pseudo / generator_proposal       (proposals only)
  clarify  3      byte-identical
  high_risk 3     byte-identical

The Claude side resolves newest revision first: the claude-v3 correction
(revision r2), then claude-v2 (revision r1), then the first tranche. The
frozen evaluation set is untouched and no new row may reach it.

    python scripts/build_distill_v1_dataset.py
"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))

from distillation_mvp.contract import (LABELS, POLICY_VERSION, SYSTEM_PROMPT,  # noqa: E402
                                       input_fingerprint, render_user)
from distillation_mvp.dataset import DEFAULT_SEED, _family_rank  # noqa: E402

TASKS = ROOT / "distillation_mvp/tasks/generation-v1"
OUT = ROOT / "distillation_mvp/data/distill-v1"
E1 = ROOT / "distillation_mvp/data/E1"
EVAL = ROOT / "distillation_mvp/eval/eval.jsonl"
DEV_RATIO = 0.10  # the new families only; E1 keeps its own 2 percent split

# label provenance for the new rows; deliberately distinct from teacher_pseudo
GENERATOR_STATE = "generator_pseudo"
GENERATOR_SOURCE = "generator_proposal"


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_jsonl(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                for row in data),
        encoding="utf-8", newline="\n")


def load_candidates():
    """Every generation-v1 candidate, newest revision first."""
    sources = (
        TASKS / "revisions/claude-v3/review_queue.jsonl",
        TASKS / "revisions/claude-v2/review_queue.jsonl",
        # the four families the first tranche held are completed in part 2
        TASKS / "output/claude/review_queue-part2.jsonl",
        TASKS / "output/claude/review_queue.jsonl",
        # the GPT side completed four families in a supplement
        TASKS / "supplements/gpt/review_queue-108.jsonl",
    )
    chosen, origin = {}, {}
    for source in sources:
        if not source.exists():
            continue
        for row in rows(source):
            if row["id"] not in chosen:
                chosen[row["id"]] = row
                origin[row["id"]] = source.relative_to(ROOT).as_posix()
    return chosen, origin


def main():
    # ── the frozen evaluation set stays exactly as published ──
    evaluation = rows(EVAL)
    frozen_ids = {row["id"] for row in evaluation}
    frozen_fingerprints = {row["input_fingerprint"] for row in evaluation}
    frozen_families = {row["family_id"] for row in evaluation}

    chosen, origin = load_candidates()
    candidates = []
    for row_id, row in chosen.items():
        if row["id"] in frozen_ids:
            raise SystemExit(f"candidate {row_id} is in the frozen evaluation set")
        fingerprint = input_fingerprint(row)
        if fingerprint in frozen_fingerprints:
            raise SystemExit(f"candidate {row_id} duplicates a frozen input")
        if row["family_id"] in frozen_families:
            raise SystemExit(f"candidate family {row['family_id']} is in the frozen evaluation set")
        candidates.append((row, fingerprint))

    splits = defaultdict(list)
    labels = {"train": Counter(), "dev": Counter()}
    for row, fingerprint in candidates:
        if row["disposition"] != "classify":
            splits[row["disposition"]].append(row)
            continue
        split = "dev" if _family_rank(DEFAULT_SEED, "sft-dev", row["family_id"]) < DEV_RATIO * (1 << 256) else "train"
        splits[split].append({
            "id": row["id"],
            "family_id": row["family_id"],
            "input_fingerprint": fingerprint,
            "policy_version": POLICY_VERSION,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": render_user(row)},
                {"role": "assistant", "content": row["proposed_label"]},
            ],
            "label_state": GENERATOR_STATE,
            "teacher_source": GENERATOR_SOURCE,
        })
        labels[split][row["proposed_label"]] += 1

    # ── E1 is reused byte-identically ──
    train = rows(E1 / "train.jsonl") + splits["train"]
    dev = rows(E1 / "dev.jsonl") + splits["dev"]
    clarify = rows(E1 / "clarify.jsonl")
    high_risk = rows(E1 / "high_risk.jsonl")

    # E1 rows keep their own provenance; the appended rows carry the generator state
    assert all(row["label_state"] == "teacher_pseudo" for row in train[:999])
    assert all(row["label_state"] == GENERATOR_STATE for row in train[999:])
    assert all(row["label_state"] == "teacher_pseudo" for row in dev[:9])
    assert all(row["label_state"] == GENERATOR_STATE for row in dev[9:])

    write_jsonl(OUT / "train.jsonl", train)
    write_jsonl(OUT / "dev.jsonl", dev)
    write_jsonl(OUT / "clarify.jsonl", clarify)
    write_jsonl(OUT / "high_risk.jsonl", high_risk)
    write_jsonl(OUT / "quarantine.jsonl", [])

    counts = {
        "train": dict(Counter(row["messages"][2]["content"] for row in train)),
        "dev": dict(Counter(row["messages"][2]["content"] for row in dev)),
    }
    states = dict(Counter(row["label_state"] for row in train + dev))
    manifest = {
        "kind": "distill_generator_pseudo",
        "policy_version": POLICY_VERSION,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "e1_reused": {
            name: {"rows": len(rows(E1 / name)), "sha256": sha256(E1 / name)}
            for name in ("train.jsonl", "dev.jsonl", "clarify.jsonl", "high_risk.jsonl")
        },
        "frozen_eval": {"rows": len(evaluation), "sha256": sha256(EVAL)},
        "new_candidates": {
            "rows": len(splits["train"]) + len(splits["dev"]),
            "families": len({row["family_id"] for row in splits["train"] + splits["dev"]}),
            "by_source": dict(Counter(
                row["source"] for row in chosen.values() if row["disposition"] == "classify")),
            "revision_sources": dict(Counter(origin.values())),
            "label_state": GENERATOR_STATE,
            "teacher_source": GENERATOR_SOURCE,
        },
        "label_counts": counts,
        "label_states": states,
        "dev_family_ratio": DEV_RATIO,
        "seed": DEFAULT_SEED,
        "outputs": {
            name: {"rows": sum(1 for _ in (OUT / name).open(encoding="utf-8")),
                    "sha256": sha256(OUT / name)}
            for name in ("train.jsonl", "dev.jsonl", "clarify.jsonl", "high_risk.jsonl", "quarantine.jsonl")
        },
        "notes": [
            "The 999 E1 training rows keep their real JEV live teacher labels and are reused "
            "byte-identically, so the Project 02 E1 experiment stays comparable.",
            "The 216 new rows are trained on generator proposals. They are pseudo-labels, not "
            "teacher labels, and are labelled generator_pseudo / generator_proposal so the two "
            "provenance kinds can never be confused downstream.",
            "No row of this dataset, and no three-teacher annotation, is used by this branch.",
        ],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")
    print(json.dumps({
        "train": len(train), "dev": len(dev),
        "train_by_label": counts["train"], "dev_by_label": counts["dev"],
        "label_states": states,
        "new_candidate_rows": manifest["new_candidates"]["rows"],
        "revision_sources": manifest["new_candidates"]["revision_sources"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
