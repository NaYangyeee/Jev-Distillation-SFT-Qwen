"""Validate authored candidates in batches and isolate failures with line provenance."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from .contract import LABELS, POLICY_VERSION, input_payload


MATRIX_PATH = Path(__file__).with_name("scenario_matrix.json")
REQUIRED = frozenset((
    "id", "family_id", "user_input", "history", "context", "source", "policy_version",
    "proposal", "disposition", "scenario", "tags", "generation_batch",
))
NAME = re.compile(r"[a-z][a-z0-9_]+")
LABEL_TEXT = re.compile(r"(?<![a-z])(?:" + "|".join(LABELS) + r")(?![a-z])", re.IGNORECASE)
DIRECT_ID = re.compile(r"(?<!\d)(?:1[3-9]\d{9}|\d{17}[\dXx])(?!\d)|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
STAGES = frozenset(("new", "unregistered", "registered", "preconsulting", "after_visit", "unknown", "none"))
TAG_REPAIRS = {"ellipse": "ellipsis"}


def compact(value):
    return "".join(
        char for char in unicodedata.normalize("NFKC", value).casefold()
        if not (char.isspace() or unicodedata.category(char).startswith("P"))
    )


def duplicate_key(row):
    payload = input_payload(row)
    return (
        compact(payload["user_input"]),
        tuple((turn["role"], compact(turn["content"])) for turn in payload["history"]),
        json.dumps(payload["context"], sort_keys=True, ensure_ascii=False),
    )


def check(raw_row, batch, plan, *, source="codex_synthetic"):
    if not isinstance(raw_row, dict) or not REQUIRED.issubset(raw_row):
        raise ValueError("missing_fields_or_non_object")
    row = dict(raw_row)
    repairs = []
    family = row["family_id"]
    identifier = row["id"]
    if (
        not isinstance(family, str) or not re.fullmatch(rf"mvp-{re.escape(batch)}-\d{{2,}}", family)
        or not isinstance(identifier, str)
        or not re.fullmatch(rf"{family}-[1-9]\d*", identifier)
        or row["generation_batch"] != batch
    ):
        raise ValueError("invalid_candidate_identity")
    if row["source"] != source or row["policy_version"] != POLICY_VERSION:
        raise ValueError("unexpected_source_or_policy")
    if row["proposal"] != plan["proposal"] or row["disposition"] != plan["disposition"]:
        raise ValueError("batch_proposal_or_disposition_mismatch")
    if not isinstance(row["scenario"], str) or not NAME.fullmatch(row["scenario"]):
        raise ValueError("invalid_scenario")
    text = row["user_input"]
    if not isinstance(text, str) or not compact(text) or len(text) > 1500:
        raise ValueError("invalid_user_input")
    if text != text.strip():
        row["user_input"] = text.strip()
        repairs.append("trimmed_user_input")
    history = row["history"]
    if not isinstance(history, list) or len(history) > 12 or any(
        not isinstance(turn, dict) or set(turn) != {"role", "content"}
        or turn["role"] not in ("user", "assistant")
        or not isinstance(turn["content"], str) or not compact(turn["content"])
        or len(turn["content"]) > 1500
        for turn in history
    ):
        raise ValueError("invalid_history")
    context = row["context"]
    if not isinstance(context, dict) or set(context) - {"stage"} or (
        "stage" in context and (not isinstance(context["stage"], str) or context["stage"] not in STAGES)
    ):
        raise ValueError("invalid_context")
    if not isinstance(row["tags"], list) or any(
        not isinstance(tag, str) or not NAME.fullmatch(tag) for tag in row["tags"]
    ):
        raise ValueError("invalid_tags")
    tags = list(dict.fromkeys(TAG_REPAIRS.get(tag, tag) for tag in row["tags"] if tag != "multi_turn"))
    if history:
        tags.append("multi_turn")
    if set(tags) != set(row["tags"]) or len(tags) != len(row["tags"]):
        repairs.append("normalized_tags")
    row["tags"] = tags
    for text_value in [row["user_input"], *(turn["content"] for turn in history)]:
        if LABEL_TEXT.search(text_value):
            raise ValueError("label_in_model_input")
        if DIRECT_ID.search(text_value):
            raise ValueError("possible_direct_identifier")
    return row, repairs


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8", newline="\n",
    )


def smoke_rows(rows):
    classified = [row for row in rows if row["disposition"] == "classify"]
    first_by_label = {}
    for row in classified:
        first_by_label.setdefault(row["proposal"], row)
    first_ids = {row["id"] for row in first_by_label.values()}
    additional = [row for row in classified if row["id"] not in first_ids]
    additional.sort(key=lambda row: (not row["history"], "asr" not in row["tags"]))
    return [*first_by_label.values(), *additional[:1]]


def validate(batches_dir, output, quarantine, report_path):
    matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    plans = matrix["batches"]
    expected_per_family = matrix["candidates_per_family"]
    valid = []
    isolated = []
    repairs = []
    seen_ids = set()
    seen_text = {}
    family_signatures = {}
    scenario_families = {}
    source_counts = Counter()
    source_digests = {}
    for path in sorted(batches_dir.glob("*.jsonl")):
        batch = path.stem
        source_digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8-sig", errors="surrogateescape") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                source_counts[batch] += 1
                candidate = None
                location = {"batch": batch, "line": line_number}
                try:
                    encoded = line.encode("utf-8", errors="surrogateescape")
                    encoded.decode("utf-8")
                    candidate = json.loads(line)
                    if batch not in plans:
                        raise ValueError("unexpected_batch")
                    row, changes = check(candidate, batch, plans[batch])
                    family = row["family_id"]
                    family_signature = (row["proposal"], row["disposition"], row["scenario"])
                    key = duplicate_key(row)
                    if row["id"] in seen_ids:
                        raise ValueError("duplicate_id")
                    if key in seen_text:
                        raise ValueError(f"duplicate_input:{seen_text[key]}")
                    if family_signatures.get(family, family_signature) != family_signature:
                        raise ValueError("family_metadata_conflict")
                    if scenario_families.get(family_signature, family) != family:
                        raise ValueError("scenario_assigned_to_multiple_families")
                except (ValueError, TypeError) as error:
                    if isinstance(error, UnicodeDecodeError):
                        reason = "invalid_utf8"
                    elif isinstance(error, json.JSONDecodeError):
                        reason = "invalid_json"
                    else:
                        reason = str(error)
                    isolated.append({
                        **location, "reason": reason,
                        "candidate_id": candidate.get("id") if isinstance(candidate, dict) else None,
                        "row_sha256": hashlib.sha256(encoded).hexdigest(),
                    })
                    continue
                seen_ids.add(row["id"])
                seen_text[key] = row["id"]
                family_signatures[family] = family_signature
                scenario_families[family_signature] = family
                if changes:
                    repairs.append({**location, "id": row["id"], "changes": changes})
                valid.append(row)

    family_sizes = Counter(row["family_id"] for row in valid)
    incomplete = {family for family, count in family_sizes.items() if count != expected_per_family}
    # Retain unaffected families if a line fails or a family crosses the declared size.
    if incomplete:
        for row in valid:
            if row["family_id"] in incomplete:
                isolated.append({
                    "batch": row["generation_batch"], "candidate_id": row["id"],
                    "reason": "incomplete_or_excess_family",
                })
        valid = [row for row in valid if row["family_id"] not in incomplete]

    classes = {label: [row for row in valid if row["proposal"] == label] for label in LABELS}
    # Round-robin keeps bounded collection representative when a short budget is used.
    ordered = [
        rows[index] for index in range(max(map(len, classes.values())))
        for rows in classes.values() if index < len(rows)
    ]
    ordered.extend(row for row in valid if row["disposition"] != "classify")
    write_jsonl(output, ordered)
    write_jsonl(quarantine, isolated)

    by_batch = Counter(row["generation_batch"] for row in valid)
    by_disposition = Counter(row["disposition"] for row in valid)
    coverage = Counter(
        tag for row in valid if row["disposition"] == "classify" for tag in row["tags"]
    )
    gaps = [
        f"{batch}: {by_batch[batch]}/{plan['families'] * expected_per_family}"
        for batch, plan in plans.items() if by_batch[batch] != plan["families"] * expected_per_family
    ]
    gaps.extend(
        f"{tag}: {coverage[tag]}/{minimum}"
        for tag, minimum in matrix["minimum_classify_tag_counts"].items() if coverage[tag] < minimum
    )
    summary = {
        "policy_version": POLICY_VERSION,
        "policy_sha256": hashlib.sha256(MATRIX_PATH.with_name("policy.json").read_bytes()).hexdigest(),
        "raw_candidate_count": sum(source_counts.values()),
        "valid_candidate_count": len(valid),
        "classification_count": by_disposition["classify"],
        "valid_family_count": len({row["family_id"] for row in valid}),
        "by_proposal": {label: len(rows) for label, rows in classes.items()},
        "by_disposition": dict(by_disposition),
        "by_batch": {batch: {"raw": source_counts[batch], "valid": by_batch[batch]} for batch in plans},
        "classification_coverage": dict(coverage),
        "classification_coverage_by_proposal": {
            label: dict(Counter(tag for row in rows for tag in row["tags"])) for label, rows in classes.items()
        },
        "quarantine_count": len(isolated),
        "repairs": repairs,
        "coverage_gaps": gaps,
        "source_sha256": source_digests,
        "validated_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "coverage_basis": "Author-assigned scenario and feature metadata, checked against the matrix. No clinical review or teacher prediction.",
        "duplicates": "Exact normalized utterance, ordered history and context; repeated short turns with distinct history remain eligible.",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=Path, default=Path("distillation_mvp/candidates/batches"))
    parser.add_argument("--output", type=Path, default=Path("distillation_mvp/candidates/validated.jsonl"))
    parser.add_argument("--quarantine", type=Path, default=Path("distillation_mvp/reports/quality_quarantine.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("distillation_mvp/reports/quality.json"))
    parser.add_argument("--smoke", type=Path, default=Path("distillation_mvp/candidates/smoke5.jsonl"))
    args = parser.parse_args()
    report = validate(args.batches, args.output, args.quarantine, args.report)
    with args.output.open(encoding="utf-8") as handle:
        write_jsonl(args.smoke, smoke_rows([json.loads(line) for line in handle]))
    print(json.dumps({key: report[key] for key in (
        "raw_candidate_count", "valid_candidate_count", "classification_count", "valid_family_count",
        "by_disposition", "quarantine_count", "coverage_gaps",
    )}, ensure_ascii=False))


if __name__ == "__main__":
    main()
