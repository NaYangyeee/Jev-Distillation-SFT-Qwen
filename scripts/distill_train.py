"""Training entry point for the pseudo-label distillation branch.

train_qlora.py admits only JEV live teacher labels, a human verdict or an
explicit fixture. That guard is a safety rail and it is left untouched: this
wrapper replaces only the dataset loader, only on this branch, and only when
--allow-generator-pseudo is passed. The model, LoRA, optimizer, trainer,
checkpointing and run specification all come from train_qlora unchanged, so the
Project 02 comparison stays like for like and only the data differs.

The rows this adds carry label_state generator_pseudo and teacher_source
generator_proposal. They are generator proposals, not teacher labels, and the
data manifest records that provenance for every split.

    python scripts/distill_train.py --allow-generator-pseudo \
        --model <local Qwen3-4B snapshot> --revision <commit> \
        --train distillation_mvp/data/distill-v1/train.jsonl \
        --dev distillation_mvp/data/distill-v1/dev.jsonl \
        --data-manifest distillation_mvp/data/distill-v1/manifest.json \
        --output <run directory>
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train_qlora  # noqa: E402

GENERATOR_STATE = "generator_pseudo"
GENERATOR_SOURCE = "generator_proposal"
CORE_LOADER = train_qlora.load_tokenized_dataset


def distill_loader(path, tokenizer, max_length, *, allow_fixture=False, allow_generator=False):
    """The core loader plus the one provenance kind this branch exists for."""
    if not allow_generator:
        return CORE_LOADER(path, tokenizer, max_length, allow_fixture=allow_fixture)

    values, seen = [], set()
    with Path(path).open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if row.get("label_state") == GENERATOR_STATE:
                    if row.get("teacher_source") != GENERATOR_SOURCE:
                        raise ValueError("generator pseudo rows must name the proposal source")
                    if row["id"] in seen:
                        raise ValueError("repeated row id")
                    seen.add(row["id"])
                    values.append(train_qlora.tokenize_example(row, tokenizer, max_length))
                else:
                    values.append(train_qlora.tokenize_example(row, tokenizer, max_length))
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not values:
        raise ValueError(f"empty dataset: {path}")
    return values


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--allow-generator-pseudo", action="store_true")
    known, rest = parser.parse_known_args()
    if not known.allow_generator_pseudo:
        raise SystemExit("this branch trains on generator pseudo-labels; pass --allow-generator-pseudo")
    sys.argv = [sys.argv[0]] + rest

    def patched(path, tokenizer, max_length, *, allow_fixture=False):
        return distill_loader(path, tokenizer, max_length, allow_fixture=allow_fixture,
                             allow_generator=True)

    train_qlora.load_tokenized_dataset = patched
    print(json.dumps({
        "mode": "generator_pseudo",
        "admitted_label_states": ["teacher_pseudo", "human_reviewed", GENERATOR_STATE],
        "core_loader_unchanged": True,
        "note": "train_qlora.py is not modified; only the dataset loader is replaced on this branch",
    }, ensure_ascii=False), flush=True)
    train_qlora.main()


if __name__ == "__main__":
    main()
