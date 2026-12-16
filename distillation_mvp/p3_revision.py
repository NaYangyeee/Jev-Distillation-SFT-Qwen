"""Offline intake of corrected Claude-side triples. Never edits the original receipt.

request exports the expected lineage without copying any prompts. inspect binds a
supplier's change ledger, raw projection, revised candidates and evidence. certify
requires a second reviewer's per-family reasons and verbatim anchors. The resulting
receipt is for acquisition only. A new cohort needs its own pinned screening decision.
"""

import argparse
from collections import defaultdict
from hashlib import sha256 as digest
import json
from pathlib import Path
import re

from . import p3_intake as intake
from .contract import POLICY_VERSION, input_fingerprint
from .p3_guard import (MODELS, ROOT, Reserved, check_dialogue, exclusions, scenario_hash,
                       strict_json, strict_rows, train_pool)
from .p3_intake import as_raw, by_id, require
from .p3_packets import generation_tasks
from .training_runtime import sha256
from .validate import compact

PAYLOAD = {"review_queue.jsonl", "train-v1.jsonl", "changes.jsonl", "provenance.json"}
INBOX = ROOT / "runs/project-03/inbox/claude"


def fingerprint(rows):
    data = sorted(rows, key=lambda r: r["id"])
    return digest(json.dumps(data, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _text(v):
    return isinstance(v, str) and bool(v.strip())


def _groups(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["family_id"]].append(row)
    return result


def _prior():
    report, data = intake.current_screen(revision=False)
    old = [r for r in data["quarantined_rows.jsonl"] if r["source"] == "claude_synthetic"]
    issues = {r["family_id"]: r for r in data["quarantine.jsonl"]}
    records = []
    for fid, group in sorted(_groups(old).items()):
        records.append({
            "family_id": fid, "previous_family_sha256": fingerprint(group),
            "previous_inputs": {r["id"]: input_fingerprint(r) for r in group},
            "issues": issues[fid]["reasons"], "finding": issues[fid]["detail"],
        })
    request = {"policy_version": POLICY_VERSION, "source": "claude_synthetic",
               "previous_receipts": dict(intake.RECEIPTS), "families": records,
               "screen": report["inputs"]["configs/p3_family_screen.json"]}
    return request, old


def _destination(output):
    output = Path(output).resolve()
    for d in ("eval", "data", "tasks", "configs"):
        require(not output.is_relative_to((ROOT / d).resolve()), "protected output location")
    output.mkdir(parents=True, exist_ok=False)
    return output


def _request_bytes(spec):
    return (json.dumps(spec, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def request(output):
    spec, old = _prior()
    path = _destination(output) / "request.json"
    path.write_bytes(_request_bytes(spec))
    return {"requested_families": len(spec["families"]), "rows": len(old),
            "request_sha256": sha256(path), "live_calls": 0}


def _check_revision(path):
    path = Path(path).resolve()
    archive = path == ARCHIVE.resolve()
    require(archive or path.parent == INBOX.resolve(), "use the dedicated Claude revision inbox")
    require(set(p.name for p in path.iterdir()) == PAYLOAD | {"manifest.json"} | ({"diff.md", "revision_log.jsonl", "sha256.json", "handoff_to_codex.md"} if archive else set())
            and all(p.is_file() and p.resolve().parent == path for p in path.iterdir()), "unexpected inventory")
    files = {name: sha256(path / name) for name in sorted(PAYLOAD | {"manifest.json"})}
    receipt = strict_json((path / "manifest.json").read_text(encoding="utf8"))
    request, old = _prior()
    require(set(receipt) == {"version", "source", "policy_version", "partition", "request_sha256", "files"}
            and re.fullmatch(r"claude-r[1-9][0-9]*", receipt["version"])
            and receipt["version"] == ("claude-r1" if archive else path.name) and receipt["source"] == request["source"]
            and receipt["policy_version"] == POLICY_VERSION and receipt["partition"] == "train-v1",
            "revision metadata conflict")
    baseline = _request_bytes(request)
    require(receipt["request_sha256"] == digest(baseline).hexdigest(), "stale correction request")
    require(receipt["files"] == {k: files[k] for k in PAYLOAD}, "revision digest conflict")
    origin = strict_json((path / "provenance.json").read_text(encoding="utf8"))
    require(set(origin) == {"author", "generator_model", "evidence", "model_snapshot"}
            and origin["generator_model"] in (MODELS["claude"], intake.SUPPLEMENT)
            and all(_text(origin[k]) for k in ("author", "evidence"))
            and (origin["model_snapshot"] is None or _text(origin["model_snapshot"])),
            "missing or unknown provenance")
    candidates = strict_rows(path / "review_queue.jsonl")
    raw = by_id(strict_rows(path / "train-v1.jsonl"))
    previous = by_id(old)
    require(by_id(candidates).keys() == raw.keys() == previous.keys(), "incomplete correction set")
    tasks = {t["generation_batch"]: t for t in generation_tasks()}
    updates = []
    reserved = Reserved(exclusions())
    for row in candidates:
        item = intake.validate(row, "claude", tasks, model=origin["generator_model"])
        check_dialogue(item)
        reserved.reject(item)
        before = previous[item["id"]]
        require(raw[item["id"]] == as_raw(row), "mismatched raw projection")
        require(all(before[k] == item[k] for k in ("family_id", "generation_batch", "proposed_label")),
                "changed card or proposal needs separate arbitration")
        updates.append(item)
    new = _groups(updates)
    changes = strict_rows(path / "changes.jsonl")
    change_map = {r["family_id"]: r for r in changes}
    require(len(changes) == len(new) and change_map.keys() == new.keys(), "change log coverage")
    for record in request["families"]:
        family = record["family_id"]
        group = new[family]
        intake.validate_family(group)
        current = {r["id"]: input_fingerprint(r) for r in group}
        require(set(current.values()) != set(record["previous_inputs"].values()),
                "unchanged or reordered input cannot resolve drift")
        note = change_map[family]
        expected = {"family_id": family, "previous_inputs": record["previous_inputs"],
                    "revised_inputs": current, "reason": note.get("reason")}
        require(note == expected and _text(note["reason"]), "missing or incorrect change evidence")
    existing, _, challenges, _ = intake.supplemented_deliveries()
    pool = train_pool() + [r for r in existing if r["id"] not in previous] + challenges
    prior_by_scenario = {scenario_hash(r): r["family_id"] for r in pool + old}
    for row in updates:
        fid = row["family_id"]
        require(prior_by_scenario.setdefault(scenario_hash(row), fid) == fid, "scenario reuse")
    require(not intake.duplicates(updates, pool), "duplicate or near-duplicate requires review")
    require(all(sha256(path / p) == h for p, h in files.items()), "bundle changed while reading")
    return receipt, origin, files, request, new


def _evidence(group, before, reviewer, author):
    require(set(reviewer) == {"reviewer", "review_type", "family_id", "previous_family_sha256",
                              "revised_family_sha256", "goal", "stage", "constraints", "resolution", "anchors",
                              "verdict", "issues"}
            and isinstance(reviewer["issues"], list)
            and set(reviewer["issues"]) <= {"scenario_drift_review", "history_context_review",
                                            "risk_review", "clarification_review", "tag_review"}
            and reviewer["verdict"] == ("hold" if reviewer["issues"] else "pass")
            and reviewer["review_type"] == "agent_review" and _text(reviewer["reviewer"])
            and reviewer["reviewer"].strip().casefold() != author.strip().casefold(),
            "independent review source required")
    require(reviewer["family_id"] == before["family_id"]
            and reviewer["previous_family_sha256"] == before["previous_family_sha256"]
            and reviewer["revised_family_sha256"] == fingerprint(group), "stale family review")
    require(all(_text(reviewer[k]) for k in ("goal", "stage", "constraints", "resolution")),
            "record goal, stage, constraints and resolution")
    anchors = reviewer["anchors"]
    require(isinstance(anchors, dict) and anchors.keys() == by_id(group).keys(), "missing variant evidence")
    for row in group:
        fields = [row["user_input"], *(turn["content"] for turn in row["history"])]
        anchor = anchors[row["id"]]
        require(_text(anchor) and len(compact(anchor)) >= 2 and any(anchor in x for x in fields),
                "untraceable evidence")


ARCHIVE = intake.TASKS / "revisions/claude-v2"
ARCHIVE_PIN = "fcc53dc4c84bd18bac3b4d0adf5c5af17e2891f6362bb8503dfb8c35ec467d05"
REVIEWS = ROOT / "configs/claude_r1_review.jsonl"
RECEIPT = ROOT / "configs/claude_r1_receipt.json"
RECEIPT_PIN = "4712437037fa8875a6cfbc7e7322e26e3cd8735bb00e1f42873a16c5bbc922a0"


def _archive_files():
    index = ARCHIVE / "sha256.json"
    require(sha256(index) == ARCHIVE_PIN, "correction archive fingerprint changed")
    manifest = strict_json(index.read_text(encoding="utf8"))
    require(manifest["revision"] == "claude-r1" and manifest["policy_version"] == POLICY_VERSION,
            "unexpected revision")
    pins = {index.relative_to(ROOT).as_posix(): ARCHIVE_PIN}
    for base, key in ((ARCHIVE, "revision_files"),
                      (intake.TASKS / "output/claude", "first_tranche_unchanged")):
        for filename, details in manifest[key].items():
            file = base / filename
            require(file.resolve().is_relative_to(base.resolve()) and sha256(file) == details["sha256"]
                    and len(file.read_bytes().splitlines()) == details["rows"],
                    f"archive or parent mismatch: {filename}")
            pins[file.relative_to(ROOT).as_posix()] = details["sha256"]
    return pins


def _ledger(previous, new, records):
    """Compare the actual fields, including repeated inputs attributed to a different model."""
    index = by_id(records)
    revised = by_id([row for group in new.values() for row in group])
    require(index.keys() == revised.keys() == previous.keys(), "incomplete row log")
    original_inputs = {input_fingerprint(r): r for r in previous.values()}
    conflicts = {}
    counts = {k: 0 for k in ("history", "context", "tags", "user_input", "generator_model")}
    for uid, row in revised.items():
        before, note = previous[uid], index[uid]
        require(note == {
            "id": uid, "family_id": row["family_id"], "variant": int(uid[-1]),
            "action": "rewritten", "reason": note.get("reason"), "scenario": row["scenario"],
            "proposed_label": row["proposed_label"], "before": before["user_input"],
            "after": row["user_input"], "history_before": before["history"], "history_after": row["history"],
            "generator_model_before": before["generator_model"], "generator_model_after": row["generator_model"],
            "review_status": "pending",
        } and _text(note["reason"]) and before["scenario"] == row["scenario"], "incorrect row log: " + uid)
        for key in counts:
            counts[key] += before[key] != row[key]
        prior = original_inputs.get(input_fingerprint(row))
        if prior is not None:
            conflicts[uid] = {"input_sha256": input_fingerprint(row), "previous": prior["generator_model"],
                              "declared": row["generator_model"]}
            if uid != prior["id"]:
                conflicts[uid]["original_id"] = prior["id"]
    return {"changed_fields": counts, "unchanged_inputs_claimed_rewritten": conflicts}


def _archived():
    pins = _archive_files()
    result = _check_revision(ARCHIVE)
    _, old = _prior()
    report = _ledger(by_id(old), result[-1], strict_rows(ARCHIVE / "revision_log.jsonl"))
    require(_archive_files() == pins, "archive changed while reading")
    return result, pins, report


def _decide(spec, new, origin, reviews, ledger):
    items = strict_rows(reviews)
    index = {row["family_id"]: row for row in items}
    require(len(items) == len(new) and index.keys() == new.keys(), "review set mismatch")
    conflicts = ledger["unchanged_inputs_claimed_rewritten"]
    findings = {}
    for prior in spec["families"]:
        fid = prior["family_id"]
        note = index[fid]
        _evidence(new[fid], prior, note, origin["author"])
        repeated = [r["id"] for r in new[fid] if r["id"] in conflicts]
        codes = list(note["issues"])
        if repeated:
            codes.append("unchanged_input_reassigned_model")
        if codes:
            findings[fid] = (codes, {"semantic_review": note["resolution"],
                                     "conflicting_source_ids": repeated})
    return findings


def _audit(result, reviews=None, *, ledger=None):
    receipt, origin, files, spec, new = result
    audit = {"version": receipt["version"], "sha256": files, "parent": spec["previous_receipts"],
             "request_sha256": receipt["request_sha256"], "provenance": origin,
             "families": {k: fingerprint(group) for k, group in sorted(new.items())},
             "status": "awaiting_semantic_review", "review_status": "pending",
             "admission_changes": 0, "trainable": 0, "live_calls": 0}
    findings = {}
    if reviews is not None:
        require(ledger is not None, "archive evidence required for certification")
        h = sha256(reviews)
        findings = _decide(spec, new, origin, reviews, ledger)
        require(sha256(reviews) == h, "review file changed")
        audit.update(status="acquisition_checked_pending_admission", review_evidence_sha256=h,
                     archive_sha256=ARCHIVE_PIN, ledger=ledger,
                     holds={fid: codes for fid, (codes, _) in findings.items()})
    return audit, findings


def receive(bundle, output, reviews=None):
    result = _check_revision(bundle)
    log = None
    if reviews is not None:
        archive, _, log = _archived()
        require(result == archive, "inbox and archived revision differ")
    audit, _ = _audit(result, reviews, ledger=log)
    output = _destination(output)
    (output / "receipt.json").write_bytes(_request_bytes(audit))
    return audit


def verified_cohort():
    """Rebuild and verify the acquisition. Preserve all original and unresolved decisions."""
    require(sha256(RECEIPT) == RECEIPT_PIN, "acquisition receipt fingerprint changed")
    result, pins, ledger = _archived()
    audit, findings = _audit(result, REVIEWS, ledger=ledger)
    require(digest(_request_bytes(audit)).hexdigest() == RECEIPT_PIN,
            "receipt does not match revised content or review")
    pins[RECEIPT.relative_to(ROOT).as_posix()] = RECEIPT_PIN
    pins[REVIEWS.relative_to(ROOT).as_posix()] = audit["review_evidence_sha256"]
    updates = by_id([r for group in result[-1].values() for r in group])
    rows, held, extra, inputs = intake.supplemented_deliveries()
    rows = [updates.get(r["id"], r) for r in rows]
    require(updates.keys() <= by_id(rows).keys(), "missing replacement")
    summary = {"version": audit["version"], "replacement_rows": len(updates),
               "reviewed_families": len(result[-1]), "unresolved_families": len(findings),
               "changed_fields": ledger["changed_fields"],
               "source_conflicts": len(ledger["unchanged_inputs_claimed_rewritten"])}
    parent = strict_json(intake.DECISIONS.read_text(encoding="utf8"))["hold"]
    require(set(result[-1]) <= parent.keys(), "unbound revision")
    for fid in parent.keys() - result[-1].keys():
        findings[fid] = (["scenario_drift_review"], parent[fid])
    return (rows, held, extra, {**inputs, **pins}), findings, summary


def revised_rows():
    """Allow exact, re-screened revision rows only. No batch-wide model override."""
    _, data = intake.current_screen()
    return by_id([r for r in data["admitted.jsonl"] if r["source"] == "claude_synthetic"
                  and r["generator_model"] == intake.SUPPLEMENT])


def followup(output):
    """Return a repair checklist with review notes and hashes. No label promotion."""
    report, _, datasets = intake._snapshot(current=True)
    admitted = datasets["admitted.jsonl"]
    blocked = datasets["quarantined_rows.jsonl"]
    pending = _groups(blocked)
    reasons = []
    for item in datasets["quarantine.jsonl"]:
        fid = item["family_id"]
        group = pending[fid]
        reasons.append({**item, "r1_family_sha256": fingerprint(group),
                        "r1_inputs": {row["id"]: input_fingerprint(row) for row in group}})
    spec = {
        "parent": "claude-r1", "receipt_sha256": RECEIPT_PIN,
        "admission_sha256": report["outputs"]["admitted.jsonl"]["sha256"],
        "policy_version": POLICY_VERSION, "families": reasons, "rows": len(blocked),
        "admitted_unchanged": len(admitted), "reason_families": report["reason_families"],
        "generation_authorized": False, "training_authorized": False,
        "requirements": [
            "只对列出的族另交有版本号的新分片。保留原件、逐行前后记录及原始模型归属。",
            "原样保留的输入需提供原始逐行来源。重新生成的输入需有新指纹及真实模型依据，禁止只改模型字段。",
            "核对三变体主体、诉求、阶段和关键事实。补充缺失历史或澄清，风险存疑项另交有资质者。",
            "接收方须另建版本凭证并重跑全量筛查。未决项保持隔离。"
        ],
    }
    path = _destination(output) / "followup.json"
    path.write_bytes(_request_bytes(spec))
    return {"rows": len(blocked), "families": len(reasons), "sha256": sha256(path), "live_calls": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("request", "inspect", "certify", "followup"):
        p = sub.add_parser(cmd)
        p.add_argument("--output", required=True, type=Path)
        if cmd in ("inspect", "certify"):
            p.add_argument("--bundle", required=True, type=Path)
        if cmd == "certify":
            p.add_argument("--reviews", required=True, type=Path)
    args = parser.parse_args()
    if args.command in ("request", "followup"):
        result = (request if args.command == "request" else followup)(args.output)
    else:
        result = receive(args.bundle, args.output, getattr(args, "reviews", None))
    print(json.dumps({k: v for k, v in result.items() if k not in ("families", "provenance")}))
