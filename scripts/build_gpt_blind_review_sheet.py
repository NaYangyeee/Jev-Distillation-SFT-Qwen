"""Legacy entry point. Use the same verified packets and opaque IDs as p3_blind."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distillation_mvp.p3_blind import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True, help="intake/reviewable.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="new cross-review directory")
    args = parser.parse_args()
    report = prepare(args.candidates, args.output)
    print(json.dumps(report["packets"]["A"]))


if __name__ == "__main__":
    main()
