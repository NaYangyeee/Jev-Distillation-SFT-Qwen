"""Reconcile the immutable generation-v1 deliveries. No model calls, no label promotion."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .contract import LABELS, POLICY, POLICY_VERSION, input_fingerprint
from .p3_guard import (INDEX, MODELS, PINS, ROOT, TASKS, Reserved, check_dialogue, exclusions,
                       normalized_hash, scenario_hash, strict_json, strict_rows, train_pool)
from .p3_packets import generation_tasks
from .p3_providers import blind_request
from .training_runtime import sha256
from .validate import REQUIRED, check, compact

# Pinned receipts, not mutable counts from a current report. Acquisition notes
# and source scripts have their own historical hashes, not today's code hashes.
RECEIPTS = {
    "gpt/quality.json": "1cf17cab178545c3c2c28cb8763a4546e4f798ba12d8955b1ace8a256b576397",
    "claude/quality.json": "0117a1819b4d871941ba2fedfa61eb0f2b4f0d690781d89eae27abf0b0ab67fa",
    "claude/quality-part2.json": "c72450f9f580eb7181ee4e41c237a0aa5b705b06e9698e1267180ab0a278de70",
}
MIXED = "MiniMax-M3.1-Flash+MiniMax-M3"
SUPPLEMENT = "MiniMax-M3"
RAW = REQUIRED - {"source", "policy_version"} | {"generator_model"}
REVIEW = RAW - {"proposal"} | {"source", "policy_version", "proposed_label", "review_status",
                               "risk_trigger", "risk_review_status"}
DECISIONS = ROOT / "configs/p3_family_screen.json"
NEAR = 0.80


def require(ok, message):
    if not ok:
        raise ValueError(message)


def by_id(rows):
    result = {}
    for row in rows:
        require(row["id"] not in result, f"duplicate ID: {row['id']}")
        result[row["id"]] = row
    return result


def as_raw(row):
    return {**{k: row[k] for k in RAW - {"proposal"}}, "proposal": row["proposed_label"]}


def validate(row, side, cards, *, kind="classify", model=None):
    require(set(row) == REVIEW, "missing or unexpected review fields")
    require(row["review_status"] == "pending" and row["risk_trigger"] is None
            and row["risk_review_status"] == "not_assessed", "invalid pending state")
    batch = row["generation_batch"]
    task = cards.get(batch, {})
    require(task.get("provider") == side and task["partition"] == "train-v1", "wrong card/partition")
    require(row["source"] == side + "_synthetic" and row["generator_model"] == (model or MODELS[side]),
            "model or source conflict")
    require(row["policy_version"] == POLICY_VERSION and row["disposition"] == kind, "policy or queue mismatch")
    label = row["proposed_label"]
    require(label in LABELS if kind == "classify" else label is None, "invalid proposal")
    raw = {**as_raw(row), "source": row["source"], "policy_version": row["policy_version"]}
    _, repairs = check(raw, batch, {"proposal": label, "disposition": kind}, source=row["source"])
    require("trimmed_user_input" not in repairs, "input requires repair")
    if kind == "classify":
        blind_request(row)
    return {**row, "partition": task["partition"], "input_fingerprint": input_fingerprint(row)}


def validate_family(rows, *, allow_mixed=False):
    name = rows[0]["family_id"]
    require(len(rows) == 3 and {r["id"] for r in rows} == {f"{name}-{n}" for n in range(1, 4)},
            f"incomplete family: {name}")
    for field in ("family_id", "partition", "generation_batch", "scenario", "source", "disposition",
                  "proposed_label", "policy_version"):
        require(len({r[field] for r in rows}) == 1, f"family {field} mismatch: {name}")
    if len({r["generator_model"] for r in rows}) > 1:
        require(allow_mixed and all(r["generator_model"] == (MODELS["claude"] if r["id"].endswith("-1")
                else SUPPLEMENT) for r in rows), f"model conflict: {name}")


def _deliveries():
    cards = {t["generation_batch"]: t for t in generation_tasks()}
    policy = strict_json((TASKS / "policy.json").read_text(encoding="utf8"))
    require(policy == {k: POLICY[k] for k in ("version", "labels", "rules")}, "task policy mismatch")
    inputs = {**PINS, "configs/p3_exclusions.json": sha256(INDEX),
              "configs/p3_family_screen.json": sha256(DECISIONS)}
    for side in MODELS:
        require(strict_rows(TASKS / f"{side}.jsonl") == [t for t in cards.values() if t["provider"] == side],
                "task deck mismatch")
    require(inputs["configs/p3_family_screen.json"] ==
            "511ea15833dc3bf6b91821a2bd44f1fa7e74f86ec1401d7d4ed95dab54ff1385",
            "semantic screening changed; issue a new version")
    expected_files = {name for name in RECEIPTS}
    sources = {}
    for name, pin in RECEIPTS.items():
        side, _ = name.split("/")
        file = TASKS / "output" / name
        require(sha256(file) == pin, "source manifest fingerprint changed")
        inputs[file.relative_to(ROOT).as_posix()] = pin
        receipt = strict_json(file.read_text(encoding="utf8"))
        require(receipt["source"] == side + "_synthetic" and receipt["policy_version"] == POLICY_VERSION
                and receipt["partition"] == "train-v1" and receipt["generator_model"] ==
                (MIXED if "part2" in name else MODELS[side]), "receipt provenance mismatch")
        if "part2" not in name:
            for asset in (f"tasks/generation-v1/{side}.jsonl", "tasks/generation-v1/policy.json"):
                hashed = sha256(ROOT / asset)
                require(receipt["file_sha256"]["distillation_mvp/" + asset] == hashed, "changed task asset")
                inputs[asset] = hashed
        for rel, spec in receipt["files"].items():
            expected_files.add(side + "/" + rel)
            path = file.parent / rel
            require(path.resolve().is_relative_to(file.parent.resolve()) and sha256(path) == spec["sha256"],
                    f"source fingerprint mismatch: {rel}")
            inputs[path.relative_to(ROOT).as_posix()] = spec["sha256"]
            data = strict_rows(path)
            require(len(data) == spec["rows"], f"invalid count: {rel}")
            sources[side, rel] = by_id(data)
    actual = {f.relative_to(TASKS / "output").as_posix() for f in (TASKS / "output").rglob("*.json*")}
    require(actual == expected_files, "delivery inventory changed; review before including new shards")
    all_rows, held, extra = [], set(), []
    for side in MODELS:
        queue = sources[side, "review_queue.jsonl"]
        part = sources[side, "train-v1-part1.jsonl"]
        hold = sources[side, "hold/incomplete.jsonl"]
        require(not part.keys() & hold.keys() and part.keys() | hold.keys() == queue.keys(), "shard IDs")
        for uid, raw in {**part, **hold}.items():
            r = validate(queue[uid], side, cards)
            require(as_raw(r) == raw, f"review/shard mismatch: {uid}")
            all_rows.append(r)
        if side == "gpt":
            held.update(hold)
            continue
        second = sources[side, "review_queue-part2.jsonl"]
        raw2 = sources[side, "train-v1-part2.jsonl"]
        require(second.keys() == raw2.keys() and second.keys() & queue.keys() == hold.keys(), "supplement overlap")
        for uid, row in second.items():
            r = validate(row, side, cards, model=MIXED)
            require(as_raw(r) == raw2[uid], "supplement shard mismatch")
            if uid in hold:
                require({**row, "generator_model": MODELS[side]} == queue[uid], "changed held variant")
            else:
                require(uid.endswith(("-2", "-3")), "unexpected supplement variant")
                all_rows.append({**r, "generator_model": SUPPLEMENT})
        for kind in ("clarify", "high_risk"):
            extra.extend(validate(row, side, cards, kind=kind) for row in sources[side, kind + ".jsonl"].values())
    by_id(all_rows + extra)
    return all_rows, held, extra, inputs


def _grams(text):
    return {text[i:i + 2] for i in range(len(text) - 1)} or {text}


def duplicates(rows, pool):
    """Exact normalized input is fatal. Screen current turns and dialogues using bigram Dice."""
    seen, ids, postings, counts, hits = set(), set(), defaultdict(set), {}, []
    for i, row in enumerate([*pool, *rows]):
        uid, family = row["id"], row["family_id"]
        key = normalized_hash(row)
        require(uid not in ids and key not in seen, f"duplicate ID or input: {uid}")
        ids.add(uid)
        seen.add(key)
        text = compact(row["user_input"])
        full = "".join(compact(t["content"]) for t in row["history"]) + text
        for field, value in (("turn", text), ("dialogue", full)):
            grams = _grams(value)
            if i >= len(pool):
                overlap = Counter(item for g in grams for item in postings[field, g])
                for other, n in sorted(overlap.items()):
                    k, other_family = other
                    size, prior = counts[field, k]
                    score = 2 * n / (size + len(grams))
                    if score >= NEAR:
                        hits.append({"id": uid, "other_id": k, "field": field, "identical_text": value == prior,
                                     "dice": round(score, 4), "same_family": family == other_family})
            for g in grams:
                postings[field, g].add((uid, family))
            counts[field, uid] = len(grams), value
    return hits


def screen(deliveries=None):
    data = deliveries if deliveries is not None else _deliveries()
    findings = strict_json(DECISIONS.read_text(encoding="utf8"))
    return _evaluate(data, {fid: (["scenario_drift_review"], note)
                            for fid, note in findings["hold"].items()})


def _evaluate(deliveries, findings):
    pool = train_pool()
    banned = Reserved(exclusions())
    rows, held, challenges, inputs = deliveries
    groups, issues, dialogue_errors = defaultdict(list), defaultdict(list), {}
    scenarios = {scenario_hash(r): r["family_id"] for r in pool}
    prior = {r["family_id"] for r in pool}
    for row in rows + challenges:
        banned.reject(row)
        fid = row["family_id"]
        require(fid not in prior and scenarios.setdefault(scenario_hash(row), fid) == fid, "family/scenario reused")
        groups[fid].append(row)
        try:
            check_dialogue(row)
        except ValueError as err:
            dialogue_errors[row["id"]] = str(err)
            issues[fid].append(str(err))
    for family, group in groups.items():
        if any(r["id"] in held for r in group):
            require(len(group) == 1, "unexpected partial hold")
            issues[family].append("incomplete_family")
        else:
            validate_family(group, allow_mixed=family.startswith(tuple(f"mvp-p3claude{i}-" for i in range(25, 29))))
    require(findings.keys() <= groups.keys(), "unbound semantic screening note")
    for fid, (codes, _) in findings.items():
        issues[fid].extend(codes)
    near = duplicates(rows + challenges, pool)
    idx = by_id(rows + challenges)
    for hit in near:
        if not hit["same_family"]:
            for uid in (hit["id"], hit["other_id"]):
                if uid in idx:
                    issues[idx[uid]["family_id"]].append("near_duplicate_review")
    blocked = {idx[uid]["family_id"] for uid in dialogue_errors}
    review = [r for r in rows if r["id"] not in held and r["family_id"] not in blocked]
    admitted = [r for r in review if not issues.get(r["family_id"])]
    rejected = [{"family_id": fid, "ids": sorted(r["id"] for r in groups[fid]), "reasons": sorted(set(reasons)),
                 "detail": findings[fid][1] if fid in findings else None} for fid, reasons in sorted(issues.items())]
    stats = {}
    for side in MODELS:
        def subset(dataset):
            return [r for r in dataset if r["source"] == side + "_synthetic"]
        values = subset(rows)
        stats[side] = {
            "candidates": len(values), "families": len({r["family_id"] for r in values}),
            "complete_by_id": sum(r["id"] not in held for r in values),
            "reviewable": len(subset(review)), "jev_offline": len(subset(admitted)),
            "proposals": dict(Counter(r["proposed_label"] for r in values)),
            "models": dict(Counter(r["generator_model"] for r in values)),
            "history": dict(Counter(" ".join(h["role"] for h in r["history"]) or "empty" for r in values)),
            "stage_by_proposal": dict(Counter(f'{r["context"].get("stage", "absent")}/{r["proposed_label"]}'
                                              for r in values)),
        }
    report = {
        "schema": "p3-intake-v1", "policy_version": POLICY_VERSION, "inputs": inputs, "sides": stats,
        "classification_pending": len(rows), "complete_by_id": len(rows) - len(held),
        "repeat_variant1_not_counted": 4, "hold_incomplete": sorted(held),
        "history_or_context_errors": dialogue_errors, "family_screen": "agent_review",
        "reviewable": len(review), "jev_offline": len(admitted), "pending_withheld_from_jev": len(rows)-len(admitted),
        "teacher_pseudo": 0, "human_approved": 0, "trainable": 0, "live_calls": 0,
        "challenges_excluded": dict(Counter(r["disposition"] for r in challenges)),
        "training_comparison_rows": len(pool), "exact_input_duplicates": 0,
        "near_algorithm": "NFKC, compact, character bigram set Dice on turn + dialogue",
        "near_threshold": NEAR, "near_hits": near, "semantic_uniqueness_proven": False,
    }
    return report, {"reviewable.jsonl": review, "admitted.jsonl": admitted, "quarantine.jsonl": rejected}


def _bytes(rows):
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode("utf8")


# Historical receipts and _deliveries() stay immutable. A supplement is a separate,
# content-bound acquisition, never a new expected hash for the first delivery.
GPT_COMPLETION = "9cc02c6d65ac4fea6c8c3294d4a958c291d7ca36100d5c4b8d5321d2bc83abff"


def supplemented_deliveries():
    rows, held, extra, inputs = _deliveries()
    path = TASKS / "supplements/gpt"
    receipt = path / "quality-part2.json"
    require(sha256(receipt) == GPT_COMPLETION, "GPT supplement receipt changed")
    meta = strict_json(receipt.read_text(encoding="utf8"))
    require(meta["baseline_receipt"]["sha256"] == RECEIPTS["gpt/quality.json"]
            and meta["policy_version"] == POLICY_VERSION and meta["generator_model"] == MODELS["gpt"]
            and meta["source"] == "gpt_synthetic" and meta["partition"] == "train-v1",
            "invalid supplement lineage")
    inputs[receipt.relative_to(ROOT).as_posix()] = GPT_COMPLETION
    expected = {"review_queue-108.jsonl", "review_queue-part2.jsonl", "train-v1-part2.jsonl"}
    require(set(meta["files"]) == expected == {p.name for p in path.glob("*.jsonl")},
            "unexpected GPT supplement inventory")
    loaded = {}
    for name, spec in meta["files"].items():
        file = path / name
        require(file.resolve().parent == path.resolve() and sha256(file) == spec["sha256"],
                f"supplement fingerprint changed: {name}")
        loaded[name] = strict_rows(file)
        require(len(loaded[name]) == spec["rows"] and sha256(file) == spec["sha256"],
                f"supplement count or content changed: {name}")
        inputs[file.relative_to(ROOT).as_posix()] = spec["sha256"]
    initial = strict_rows(TASKS / "output/gpt/review_queue.jsonl")
    full = loaded["review_queue-108.jsonl"]
    require(full[:100] == initial and len(full) == 108, "changed initial queue")
    additions = by_id(full[100:])
    expected_new = {key[:-1] + n for key in held for n in ("2", "3")}
    require(set(additions) == expected_new == set(meta["new_ids"]) and len(additions) == 8,
            "unexpected variants")
    second = by_id(loaded["review_queue-part2.jsonl"])
    raw = by_id(loaded["train-v1-part2.jsonl"])
    require(set(second) == set(raw) == held | expected_new, "supplement overlap")
    current = by_id(full)
    cards = {t["generation_batch"]: t for t in generation_tasks()}
    for uid, row in second.items():
        require(row == current[uid] and as_raw(row) == raw[uid], "supplement projection mismatch")
    # Release only the structural hold, after proving all four triples are complete.
    # The versioned drift screen still runs on every family.
    extended = rows + [validate(row, "gpt", cards) for row in additions.values()]
    indexed = by_id(extended + extra)
    for key in held:
        validate_family([indexed[key[:-1] + str(n)] for n in (1, 2, 3)])
    return extended, set(), extra, inputs


def current_deliveries():
    from .p3_revision import verified_cohort
    return verified_cohort()[0]


def current_screen(*, revision=True):
    if revision:
        from .p3_revision import verified_cohort
        deliveries, findings, audit = verified_cohort()
        stats, data = _evaluate(deliveries, findings)
        stats["revision"] = audit
    else:
        deliveries = supplemented_deliveries()
        stats, data = screen(deliveries)
    rows, _, challenges, _ = deliveries
    # A drift finding applies to the entire triple. Keep the review and JEV
    # queues disjoint from it even if individual turns are well formed.
    admitted = data["admitted.jsonl"]
    rejected = data["quarantine.jsonl"]
    ids = {r["id"] for r in admitted}
    blocked = {uid for item in rejected for uid in item["ids"]}
    require(not ids & blocked and ids | blocked == set(by_id(rows)), "incomplete accounting")
    data["reviewable.jsonl"] = admitted
    data["pending_review.jsonl"] = admitted
    data["quarantined_rows.jsonl"] = [r for r in rows if r["id"] in blocked]
    for kind in ("clarify", "high_risk"):
        data[kind + ".jsonl"] = [r for r in challenges if r["disposition"] == kind]
    stats.update(schema="p3-intake-v3" if revision else "p3-intake-v2",
                 repeat_variant1_not_counted=8, reviewable=len(admitted),
                 admitted=len(admitted), quarantine=len(blocked), quarantined_families=len(rejected),
                 pending_review=len(admitted), review_status_pending=len(rows),
                 pending_review_basis="All admitted rows await a new blinded review. No training approval.",
                 audit_basis="Model identity checked against pinned receipts, not provider attestation.",
                 reason_families=dict(Counter(code for item in rejected for code in item["reasons"])))
    for side, counts in stats["sides"].items():
        counts["admitted"] = counts["reviewable"] = counts["pending_review"] = counts["jev_offline"]
        counts["quarantine"] = counts["candidates"] - counts["admitted"]
    return stats, data


def prepare_current(output):
    report, files, _ = _snapshot(current=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, blob in files.items():
        (output / name).write_bytes(blob)
    return report


def _snapshot(*, current=False, revision=True):
    import hashlib
    report, datasets = current_screen(revision=revision) if current else screen()
    files = {name: _bytes(rows) for name, rows in datasets.items()}
    report["outputs"] = {name: {"rows": len(datasets[name]), "sha256": hashlib.sha256(data).hexdigest()}
                         for name, data in files.items()}
    files["manifest.json"] = (json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf8")
    return report, files, datasets


def _read(path, name):
    path = Path(path)
    require(path.name == name, "incorrect admission class")
    meta = strict_json((path.parent / "manifest.json").read_text(encoding="utf8"))
    schema = meta.get("schema")
    require(schema in {"p3-intake-v1", "p3-intake-v2", "p3-intake-v3"}, "unknown intake schema")
    _, files, datasets = _snapshot(current=schema != "p3-intake-v1", revision=schema == "p3-intake-v3")
    for file, expected in files.items():
        require((path.parent / file).read_bytes() == expected, f"stale or modified admission: {file}")
    return datasets[name]


def read_admitted(path):
    return _read(path, "admitted.jsonl")


def read_reviewable(path):
    return _read(path, "reviewable.jsonl")


def prepare(output):
    report, files, _ = _snapshot()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (output / name).write_bytes(data)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--current", action="store_true", help="Verify GPT 108 and the Claude r1 revision")
    args = parser.parse_args()
    result = (prepare_current if args.current else prepare)(args.output)
    print(json.dumps({k: v for k, v in result.items() if k not in ("inputs", "outputs")}, ensure_ascii=False))
