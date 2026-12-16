"""Project 03 deterministic joins. An incomplete triple never reaches the reviewer or SFT."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .contract import LABELS, POLICY_VERSION, input_fingerprint
from .p3_providers import blind_request, validate_record
from .training_runtime import sha256, write_json
from .validate import write_jsonl

PROVIDERS = ("jev", "gpt", "claude")
QUEUES = ("teacher_consensus", "needs_human_review", "failures", "quarantine",
          "clarify", "high_risk", "human_adjudicated", "accepted")


def _issues(row, *, allow_fixture):
    """Return integrity errors separately from repairable failures."""
    sample = row["id"]
    fp = input_fingerprint(row)
    teachers = row["teachers"]
    errors, failures = [], []
    if (row.get("sample_id") != sample or not isinstance(sample, str) or not sample
            or row.get("input_fingerprint") != fp or row.get("policy_version") != POLICY_VERSION):
        errors.append("candidate_identity")
    if not isinstance(teachers, dict) or set(teachers) - set(PROVIDERS):
        return ["unexpected_teachers"], failures
    sources = set()
    for provider in PROVIDERS:
        record = teachers.get(provider)
        if record is None:
            failures.append(f"{provider}:missing")
            continue
        if not isinstance(record, dict) or any(record.get(k) != v for k, v in (
                ("sample_id", sample), ("provider", provider), ("policy_version", POLICY_VERSION),
                ("input_fingerprint", fp))):
            errors.append(f"{provider}:identity_mismatch")
            continue
        source = record.get("source")
        if source not in ("live", "manual_import", "fixture") or (source == "fixture" and not allow_fixture):
            errors.append(f"{provider}:invalid_origin")
        else:
            sources.add(source)
        if record.get("error") in ("conflicting_jev_results", "fingerprint_mismatch"):
            errors.append(f"{provider}:{record['error']}")
        elif not validate_record(record):
            failures.append(f"{provider}:{record.get('error') or 'invalid_response'}")
    if "fixture" in sources and len(sources) > 1:
        errors.append("mixed_fixture")
    if not errors and not failures and "fixture" not in sources:
        versions = [teachers[p]["model_version"].strip().casefold() for p in PROVIDERS]
        if len(set(versions)) != len(PROVIDERS):
            errors.append("same_model_under_multiple_providers")
    return errors, failures


def _labels(row, *, allow_fixture):
    try:
        blind_request(row)
        errors, failures = _issues(row, allow_fixture=allow_fixture)
        if errors or failures:
            raise ValueError(f"invalid teacher evidence: {errors + failures}")
        return {row["teachers"][p]["prediction"] for p in PROVIDERS}
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("malformed teacher evidence") from exc


def _reason(labels):
    return "two_vs_one" if len(labels) == 2 else "all_different"


def verify_disagreement(row):
    labels = _labels(row, allow_fixture=False)
    if (len(labels) < 2 or row.get("status") != "needs_human_review"
            or row.get("disagreement_reason") != _reason(labels) or row.get("final_label") is not None):
        raise ValueError("review requires a valid unresolved disagreement")


def evidence_sha256(row):
    blob = json.dumps(row["teachers"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def _decision(row):
    if (row.get("reviewer") != "Nayang" or not isinstance(row.get("reason"), str)
            or not row["reason"].strip()):
        raise ValueError("a decision requires Nayang and a reason")
    if row.get("status") == "quarantined" and row.get("final_label") is None:
        return
    if row.get("status") != "human_adjudicated" or row.get("final_label") not in LABELS:
        raise ValueError("invalid adjudication or quarantine")


def verify_accepted(row, *, allow_fixture=False):
    labels = _labels(row, allow_fixture=allow_fixture)
    if len(labels) == 1:
        if row.get("status") != "teacher_consensus" or row.get("final_label") not in labels:
            raise ValueError("unanimous prediction must equal the accepted label")
    else:
        _decision(row)
        if "evidence_sha256" in row and row["evidence_sha256"] != evidence_sha256(row):
            raise ValueError("review evidence changed")
        if row["status"] != "human_adjudicated":
            raise ValueError("only adjudicated disagreements can enter the pool")


def reconcile(rows, results, reviews=(), *, allow_fixture=False):
    """Join by ID, then recheck input, policy, provenance and the original response."""
    index = {r["id"]: r for r in rows}
    if not index or len(index) != len(rows):
        raise ValueError("expected nonempty, unique candidate IDs")
    records = defaultdict(dict)
    duplicates = defaultdict(list)
    for result in results:
        key, provider = result.get("sample_id"), result.get("provider")
        if key not in index or provider not in PROVIDERS:
            raise ValueError("foreign sample or provider in results")
        if provider in records[key]:
            duplicates[key].append(result)
        else:
            records[key][provider] = result
    decisions = {}
    for review in reviews:
        key = review.get("sample_id")
        if key not in index or key in decisions:
            raise ValueError("unknown or duplicate review")
        _decision(review)
        if (review.get("policy_version") != POLICY_VERSION
                or review.get("input_fingerprint") != input_fingerprint(index[key])):
            raise ValueError("stale review fingerprint or policy")
        decisions[key] = review

    queues = {name: [] for name in QUEUES}
    reasons = Counter()
    for key, candidate in index.items():
        if any(field in candidate for field in ("final_label", "status", "teachers", "reviewer", "reason")):
            raise ValueError("use raw candidates, never a previous classification output")
        row = {**candidate, "sample_id": key, "teachers": records[key]}
        row.setdefault("input_fingerprint", input_fingerprint(row))
        scope = row["disposition"]
        if scope in ("clarify", "high_risk"):
            queues[scope].append({**row, "status": scope})
            continue
        blind_request(row)
        errors, failures = _issues(row, allow_fixture=allow_fixture)
        if duplicates[key]:
            errors.append("duplicate_teacher")
            row["duplicates"] = duplicates[key]
        if errors or failures:
            queue = "quarantine" if errors else "failures"
            queues[queue].append({**row, "status": "quarantined" if errors else "needs_relabel",
                                  "issues": errors + failures})
            continue
        labels = {record["prediction"] for record in row["teachers"].values()}
        if len(labels) == 1:
            row.update(status="teacher_consensus", final_label=next(iter(labels)))
        else:
            row.update(status="needs_human_review", disagreement_reason=_reason(labels))
            reasons[row["disagreement_reason"]] += 1
            if key in decisions:
                decision = decisions.pop(key)
                if "evidence_sha256" in decision and decision["evidence_sha256"] != evidence_sha256(row):
                    raise ValueError("review refers to different teacher evidence")
                row["evidence_sha256"] = evidence_sha256(row)
                # Never merge the whole review object. The candidate and evidence are authoritative.
                row.update({k: decision.get(k) for k in ("status", "final_label", "reason", "reviewer")})
                if row["status"] == "quarantined":
                    queues["quarantine"].append(row)
                    continue
        queues[row["status"]].append(row)
        if row["status"] != "needs_human_review":
            verify_accepted(row, allow_fixture=allow_fixture)
            queues["accepted"].append(row)
    if decisions:
        raise ValueError("review does not match a current valid disagreement")

    unanimous = len(queues["teacher_consensus"])
    complete = unanimous + sum(reasons.values())
    stats = {
        "policy_version": POLICY_VERSION, "candidates": len(index),
        "counts": {name: len(group) for name, group in queues.items()},
        "valid_triples": complete, "disagreements_before_review": dict(reasons),
        "issues": dict(Counter(issue for name in ("quarantine", "failures")
                               for r in queues[name] for issue in r.get("issues", []))),
        "model_versions": {provider: dict(Counter(
            t["model_version"] for group in records.values()
            if (t := group.get(provider)) and validate_record(t)
        )) for provider in PROVIDERS},
        "unanimity_among_valid_triples": unanimous / complete if complete else None,
        "accepted_label_counts": dict(Counter(r["final_label"] for r in queues["accepted"])),
        "fixture_mode": allow_fixture, "independent_accuracy": None,
        "generator_sources": dict(Counter(r.get("source", "unknown") for r in rows)),
        "note": "Agreement only. Generator self-labels are not independent teacher evidence.",
    }
    return queues, stats


def publish(output, queues, stats):
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    files = {}
    for name, group in queues.items():
        path = output / f"{name}.jsonl"
        write_jsonl(path, group)
        files[path.name] = sha256(path)
    write_json(output / "report.json", {**stats, "sha256": files})
