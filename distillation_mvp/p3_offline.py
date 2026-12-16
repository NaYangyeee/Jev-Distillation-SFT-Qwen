"""One offline replay of the Project 03 engineering tranche, with no credentials."""

import argparse
from collections import Counter
import json
from pathlib import Path

from . import p3_blind, p3_experiments, p3_intake, p3_jev
from .contract import LABELS, POLICY_VERSION, input_fingerprint
from .p3_guard import ROOT, TASKS, strict_rows
from .p3_packets import write_generation
from .training_runtime import sha256, write_json
from .validate import write_jsonl

REPORTS = ROOT / "reports/project03_20261215"


def historical_review(output):
    """Account for legacy, exposed review data without converting it to blind answers."""
    path = REPORTS / "gpt_tranche_cross_review.jsonl"
    if sha256(path) != "f107097a1d88844250db533c108981c93f44420d8b68a50343de323a976ca42c":
        raise ValueError("historical review digest changed")
    queue = p3_intake.by_id(strict_rows(TASKS / "output/gpt/review_queue.jsonl"))
    reviews = []
    for record in strict_rows(path):
        row = queue.pop(record["sample_id"])
        if (record["review_status"] != "pending" or record["policy_version"] != POLICY_VERSION
                or record["primary_intent"] not in LABELS or record["reviewer_role"] != "claude_side_cross_review"):
            raise ValueError("invalid historical review")
        reviews.append({"id": row["id"], "input_fingerprint": input_fingerprint(row),
                        "binding": "retrospective_by_id", "review_type": "agent_review", "review_status": "pending",
                        "reviewer_role": record["reviewer_role"], "reviewer_model": None, "strict_blind": False,
                        "prediction": record["primary_intent"], "policy_gap": record["policy_gap"],
                        "agrees": record["primary_intent"] == row["proposed_label"]})
    if queue:
        raise ValueError("incomplete historical review")
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "agent_review.jsonl", reviews)
    summary = {"review_type": "agent_review", "rows": len(reviews), "source_sha256": sha256(path),
               "same_as_proposal": sum(r["agrees"] for r in reviews),
               "policy_gaps": dict(Counter(r["policy_gap"] for r in reviews if r["policy_gap"])),
               "usable_as_strict_blind": 0, "independent_accuracy": None,
               "caveat": "Earlier reviewer could infer strata. No per-row model identity or anonymous receipt."}
    write_json(output / "summary.json", summary)
    return summary


def replay(output, b_results=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cards = write_generation(output / "cards")
    screen = p3_intake.prepare(output / "intake")
    candidates = output / "intake/reviewable.jsonl"
    packet = output / "blind"
    blind = p3_blind.prepare(candidates, packet)
    admitted = output / "intake/admitted.jsonl"
    rows = p3_intake.read_admitted(admitted)
    plan = p3_jev.prepare(rows, sha256(admitted), output / "jev")
    mock = p3_jev.rehearse(output / "jev", plan, output / "rehearsal")
    history = historical_review(output / "historical")
    write_json(output / "experiments.json", p3_experiments.plan(p3_experiments.load_config()))
    report = {"policy_version": POLICY_VERSION, "task_cards": cards["tasks"],
              "classification_pending": screen["classification_pending"], "admitted_offline": len(rows),
              "blind_packets": {k: v["rows"] for k, v in blind["packets"].items()},
              "historical_exposed": history["rows"], "live_calls": 0, "trainable_additions": 0,
              "mock_first": mock["first_attempts"], "mock_replay": mock["resume_attempts"]}
    if b_results is not None:
        b = p3_blind.partial(candidates, packet, "B", b_results, output / "cross_review")
        report["B"] = {k: b[k] for k in ("rows", "agreed", "disagreements", "result_sha256")}
    report["sha256"] = {p.relative_to(output).as_posix(): sha256(p) for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "replay.json", report)
    return report


def _current_plans(output, screen, a, b):
    from .p3_dev_v2 import write_plan
    admitted = output / "intake/admitted.jsonl"
    rows = p3_intake.read_admitted(admitted)
    plan = p3_jev.prepare(rows, sha256(admitted), output / "jev")
    mock = p3_jev.rehearse(output / "jev", plan, output / "rehearsal")
    experiment = p3_experiments.offline(admitted, output / "jev", output / "experiments")
    dev = write_plan(output / "dev-v2")
    summary = {
        "policy_version": POLICY_VERSION, "schema": screen["schema"], "version": experiment["version"],
        "classification_pending": screen["classification_pending"], "admitted_offline": len(rows),
        "quarantine": screen["quarantine"], "pending_review": screen["pending_review"],
        "blind_packets": {"A": a["rows"], "B": b["rows"]}, "dev_plan": dev["targets"],
        "live_calls": 0, "trainable_additions": 0, "mock_first": mock["first_attempts"],
        "mock_replay": mock["resume_attempts"], "gpu_runs": 0,
    }
    if (a["rows"] + b["rows"] != len(rows) or len(rows) != experiment["pending_jev"]
            or len(rows) != summary["mock_first"] or summary["mock_replay"]):
        raise ValueError("inconsistent joint admission or rehearsal")
    # Random identifiers and reviewer returns are specific to an issuance.
    summary["sha256"] = {
        p.relative_to(output).as_posix(): sha256(p)
        for folder in ("intake", "jev", "experiments", "rehearsal", "dev-v2")
        for p in sorted((output / folder).rglob("*")) if p.is_file()
    }
    write_json(output / "replay.json", summary)
    return summary


def replay_current(output):
    output = Path(output)
    if output.resolve().is_relative_to(ROOT.parent) and not output.resolve().is_relative_to(
            ROOT / "runs/project-03"):
        raise ValueError("use a new runs/project-03 directory")
    output.mkdir(parents=True, exist_ok=False)
    screen = p3_intake.prepare_current(output / "intake")
    candidates = output / "intake/reviewable.jsonl"
    a, b = [p3_blind.issue(candidates, output / folder, route, size=36, admitted_only=True)
            for route, folder in (("A", "e5c4"), ("B", "a0d3"))]
    return _current_plans(output, screen, a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--b-results", type=Path, help="optional authentic B.agent_review.jsonl")
    parser.add_argument("--current", action="store_true", help="Joint r1 intake, blind issues and CPU rehearsal")
    args = parser.parse_args()
    if args.current and args.b_results:
        parser.error("historical review results cannot be imported into a new issue")
    result = replay_current(args.output) if args.current else replay(args.output, args.b_results)
    print(json.dumps({k: v for k, v in result.items() if k != "sha256"}, ensure_ascii=False))
