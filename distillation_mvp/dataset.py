"""Freeze evaluation inputs and export single-teacher hard-label SFT datasets."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from distillation_mvp.contract import (
    LABELS,
    POLICY_VERSION,
    SYSTEM_PROMPT,
    input_fingerprint,
    load_jsonl,
    render_user,
)
from distillation_mvp.teacher import parse_response, response_status


DEFAULT_SEED = "jev-mvp-20261207"
SPECIAL_SCOPES = ("clarify", "high_risk")
EVAL_SCOPE = "teacher_agreement"
FIXTURE_SOURCES = ("jev_mock", "jev_historical")


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _load_snapshot(path):
    path = Path(path)
    source_hash = _sha256(path.read_bytes())
    records = load_jsonl(path)
    if source_hash != _sha256(path.read_bytes()):
        raise ValueError(f"input changed while reading: {path}")
    return records, source_hash


def _publish(destination, artifacts, metadata):
    """Publish one immutable set of files, or allow an exact repeated run."""
    destination = Path(destination)
    files = {
        name: "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode("utf-8")
        for name, rows in artifacts.items()
    }
    manifest = {
        **metadata,
        "policy_version": POLICY_VERSION,
        "system_prompt_sha256": _sha256(SYSTEM_PROMPT.encode("utf-8")),
        "outputs": {
            name: {"sha256": _sha256(blob), "rows": len(artifacts[name])}
            for name, blob in files.items()
        },
    }
    files["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.mkdir()
    except FileExistsError:
        if destination.is_dir() and {p.name for p in destination.iterdir()} == files.keys() and all(
            (destination / name).is_file() and (destination / name).read_bytes() == blob
            for name, blob in files.items()
        ):
            return manifest
        raise ValueError(f"output already contains a different package: {destination}") from None
    created = []
    try:
        # A manifest marks all payloads complete. Publish it with a same-directory replace.
        for name, blob in files.items():
            target = destination / (".manifest.tmp" if name == "manifest.json" else name)
            with target.open("xb") as handle:
                created.append(target)
                handle.write(blob)
        created[-1].replace(destination / "manifest.json")
    except OSError:
        for target in created:
            target.unlink(missing_ok=True)
        destination.rmdir()
        raise
    return manifest


def _nonempty_str(value):
    return isinstance(value, str) and bool(value.strip())


def _valid_candidate(row):
    history = row.get("history")
    return (
        all(_nonempty_str(row.get(key)) for key in ("id", "family_id", "user_input"))
        and row.get("policy_version") == POLICY_VERSION
        and row.get("source") == "codex_synthetic"
        and row.get("disposition") in ("classify", *SPECIAL_SCOPES)
        and isinstance(row.get("context"), dict)
        and isinstance(history, list)
        and all(
            isinstance(turn, dict) and set(turn) == {"role", "content"}
            and turn["role"] in ("user", "assistant") and _nonempty_str(turn["content"])
            for turn in history
        )
    )


def _prepare_candidates(rows):
    ids = Counter(row["id"] for row in rows if _nonempty_str(row.get("id")))
    valid, rejected = [], []
    for line, row in enumerate(rows, 1):
        item = {"row_number": line, "id": row.get("id")}
        if not _valid_candidate(row):
            rejected.append({**item, "reason": "invalid_candidate"})
            continue
        fingerprint = input_fingerprint(row)
        if ids[row["id"]] != 1:
            rejected.append({**item, "reason": "duplicate_candidate_id"})
        elif row.get("input_fingerprint", fingerprint) != fingerprint:
            rejected.append({**item, "reason": "candidate_fingerprint_mismatch"})
        else:
            valid.append((row, fingerprint))
    fingerprints = Counter(fingerprint for _, fingerprint in valid)
    for row, fingerprint in valid:
        if fingerprints[fingerprint] != 1:
            rejected.append({"id": row["id"], "input_fingerprint": fingerprint, "reason": "duplicate_candidate_input"})
    return sorted((p for p in valid if fingerprints[p[1]] == 1), key=lambda p: p[0]["id"]), rejected


def _family_rank(seed, namespace, family_id):
    return int(_sha256(f"{seed}\n{namespace}\n{family_id}".encode("utf-8")), 16)


def _input_row(row, fingerprint):
    return {
        "id": row["id"],
        "family_id": row["family_id"],
        "input_fingerprint": fingerprint,
        "policy_version": row["policy_version"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": render_user(row)},
        ],
    }


def freeze_evaluation(input_path, output_dir, holdout_per_label=18, seed=DEFAULT_SEED):
    if holdout_per_label <= 0:
        raise ValueError("holdout-per-label must be positive")
    records, candidate_hash = _load_snapshot(input_path)
    candidates, rejected = _prepare_candidates(records)
    groups = defaultdict(list)
    for row, _ in candidates:
        groups[row["family_id"]].append(row)
    selected = {
        family for family, members in groups.items()
        if any(row["disposition"] in SPECIAL_SCOPES for row in members)
    }
    proposals = {
        family: Counter(row["proposal"] for row in members
                        if row["disposition"] == "classify" and row.get("proposal") in LABELS)
        for family, members in groups.items()
    }
    coverage = sum((proposals[family] for family in selected), Counter())
    ordered = sorted(groups, key=lambda family: (_family_rank(seed, "eval", family), family))
    for family in ordered:
        if family in selected or not any(
            coverage[label] < holdout_per_label and proposals[family][label] for label in LABELS
        ):
            continue
        selected.add(family)
        coverage.update(proposals[family])
    evaluation = [
        {**_input_row(row, fingerprint),
         "evaluation_scope": EVAL_SCOPE if row["disposition"] == "classify" else row["disposition"]}
        for row, fingerprint in candidates if row["family_id"] in selected
    ]
    if not any(row["evaluation_scope"] == EVAL_SCOPE for row in evaluation):
        raise ValueError("evaluation requires at least one ordinary classification case")
    return _publish(output_dir, {"eval.jsonl": evaluation}, {
        "kind": "frozen_synthetic_evaluation",
        "candidate_sha256": candidate_hash,
        "candidate_rejections": dict(Counter(row["reason"] for row in rejected)),
        "seed": seed,
        "holdout_per_label_target": holdout_per_label,
        "selection_proposal_counts": {label: coverage[label] for label in LABELS},
        "scope_counts": dict(Counter(row["evaluation_scope"] for row in evaluation)),
        "families": len(selected),
    })


def _load_frozen(path):
    path = Path(path)
    manifest = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8"))
    evaluation, source_hash = _load_snapshot(path)
    artifact = manifest.get("outputs", {}).get(path.name, {})
    if (
        manifest.get("kind") != "frozen_synthetic_evaluation"
        or manifest.get("policy_version") != POLICY_VERSION
        or manifest.get("system_prompt_sha256") != _sha256(SYSTEM_PROMPT.encode("utf-8"))
        or artifact.get("sha256") != source_hash
        or artifact.get("rows") != len(evaluation)
    ):
        raise ValueError("frozen evaluation manifest or content checksum mismatch")
    return evaluation, source_hash


def valid_teacher_prediction(row, source="jev_live"):
    if (
        row.get("source") != source
        or row.get("policy_version") != POLICY_VERSION
        or row.get("collection_status") != "ok"
        or row.get("format_valid") is not True
        or row.get("error")
        or row.get("prediction") not in LABELS
    ):
        return None
    raw = row.get("raw_response")
    if parse_response(raw).get("prediction") == row["prediction"] and response_status(raw) is None:
        return row["prediction"]
    return None


def _teacher_index(ledger, teacher_source):
    successful = defaultdict(set)
    known = set()
    exact = set()
    for row in ledger:
        if row.get("source") != teacher_source:
            continue
        if not _nonempty_str(row.get("id")) or not _nonempty_str(row.get("input_fingerprint")):
            continue
        key = (row["id"], row["input_fingerprint"])
        known.add(row["id"])
        exact.add(key)
        prediction = valid_teacher_prediction(row, source=teacher_source)
        if prediction is not None:
            successful[key].add(prediction)
    return successful, known, exact


def export_sft(input_path, ledger_path, frozen_eval_path, output_dir, *, test_source=None, seed=DEFAULT_SEED, dev_ratio=0.02):
    if not 0 <= dev_ratio < 1:
        raise ValueError("dev-ratio must be in [0, 1)")
    if test_source is not None and test_source not in FIXTURE_SOURCES:
        raise ValueError("unknown fixture source")
    teacher_source = test_source or "jev_live"
    label_state = "teacher_fixture" if test_source else "teacher_pseudo"
    evaluation, eval_sha256 = _load_frozen(frozen_eval_path)
    frozen_ids = {row["id"]: row["input_fingerprint"] for row in evaluation}
    frozen_fingerprints = set(frozen_ids.values())
    frozen_families = {row["family_id"] for row in evaluation}
    records, candidate_hash = _load_snapshot(input_path)
    candidates, rejected = _prepare_candidates(records)
    ledger, ledger_hash = _load_snapshot(ledger_path)
    successful, known, exact = _teacher_index(ledger, teacher_source)
    splits = {name: [] for name in ("train", "dev", *SPECIAL_SCOPES)}
    labels = {"train": Counter(), "dev": Counter()}
    held_out = 0
    proposals_compared = 0
    proposals_agree = 0
    for row, fingerprint in candidates:
        item = _input_row(row, fingerprint)
        key = (row["id"], fingerprint)
        if row["id"] in frozen_ids and frozen_ids[row["id"]] != fingerprint:
            rejected.append({"id": row["id"], "reason": "frozen_input_changed"})
            continue
        if row["disposition"] in SPECIAL_SCOPES:
            splits[row["disposition"]].append({**item, "evaluation_scope": row["disposition"]})
            continue
        if row["family_id"] in frozen_families or fingerprint in frozen_fingerprints:
            held_out += 1
            continue
        predictions = successful.get(key, set())
        if len(predictions) != 1:
            if len(predictions) > 1:
                reason = "conflicting_teacher_predictions"
            elif key in exact:
                reason = "teacher_result_invalid"
            elif row["id"] in known:
                reason = "teacher_fingerprint_mismatch"
            else:
                reason = "teacher_result_missing"
            rejected.append({"id": row["id"], "input_fingerprint": fingerprint, "reason": reason})
            continue
        prediction = next(iter(predictions))
        split = "dev" if _family_rank(seed, "sft-dev", row["family_id"]) < dev_ratio * (1 << 256) else "train"
        splits[split].append({
            **item,
            "messages": [*item["messages"], {"role": "assistant", "content": prediction}],
            "label_state": label_state,
            "teacher_source": teacher_source,
        })
        labels[split][prediction] += 1
        if row.get("proposal") in LABELS:
            proposals_compared += 1
            proposals_agree += prediction == row["proposal"]
    artifacts = {f"{name}.jsonl": rows for name, rows in splits.items()}
    artifacts["quarantine.jsonl"] = rejected
    return _publish(output_dir, artifacts, {
        "kind": "mvp_teacher_fixture" if test_source else "mvp_teacher_pseudo",
        "candidate_sha256": candidate_hash,
        "teacher_ledger_sha256": ledger_hash,
        "frozen_eval_sha256": eval_sha256,
        "teacher_source": teacher_source,
        "ledger_rows": len(ledger),
        "held_out_classifications": held_out,
        "label_counts": {split: dict(counts) for split, counts in labels.items()},
        "quarantine_reasons": dict(Counter(row["reason"] for row in rejected)),
        "generator_proposal_diagnostics": {"compared": proposals_compared, "agree": proposals_agree},
        "dev_family_ratio": dev_ratio,
        "seed": seed,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze-eval")
    export = commands.add_parser("export")
    for command in (freeze, export):
        command.add_argument("--input", required=True)
        command.add_argument("--output-dir", required=True)
        command.add_argument("--seed", default=DEFAULT_SEED)
    freeze.add_argument("--holdout-per-label", type=int, default=18)
    export.add_argument("--ledger", required=True)
    export.add_argument("--frozen-eval", required=True)
    export.add_argument("--test-source", choices=FIXTURE_SOURCES)
    export.add_argument("--dev-ratio", type=float, default=0.02)
    args = parser.parse_args()
    try:
        if args.command == "freeze-eval":
            manifest = freeze_evaluation(args.input, args.output_dir, args.holdout_per_label, args.seed)
        else:
            manifest = export_sft(args.input, args.ledger, args.frozen_eval, args.output_dir,
                                  test_source=args.test_source, seed=args.seed, dev_ratio=args.dev_ratio)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"dataset: {exc}\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
