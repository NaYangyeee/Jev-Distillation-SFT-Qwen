"""Offline agent review. For fresh sessions use issue and collect.

Give each reviewer ONLY the contents of one public/<opaque>/ directory.
The coordinator keeps private/manifest.json, candidate files and all returns
separate. A fresh session is an operational requirement, not a fact proved
by an anonymous file. Write returns to a separate directory as <opaque>.json
with packet_sha256 (items.jsonl bytes), reviewer_model, and answers (one
object with id, prediction, disposition per ticket), or <opaque>.jsonl below.
Legacy prepare/validate/partial/merge replay v1 only.

Keep the manifest and reviewable.jsonl with the coordinator.
Return one object per ticket, e.g. {"id":"b-...", "review_type":"agent_review",
"reviewer_model":"GPT-6 (Codex)", "packet_sha256":"...", "prediction":"info",
"disposition":"classify"}. For clarify/high_risk the prediction must be null.
A model name is a declaration, not proof of identity or independent adjudication.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import hmac
import json
from pathlib import Path
import re
import secrets
import unicodedata

from .contract import LABELS, POLICY, POLICY_VERSION, input_fingerprint
from .p3_packets import ticket
from .p3_intake import REVIEW, SUPPLEMENT
from .p3_guard import Reserved, check_dialogue, exclusions, strict_json
from .p3_providers import blind_request
from .training_runtime import write_json
from .validate import LABEL_TEXT, duplicate_key, write_jsonl


CODEX = "GPT-6 (Codex)"
MINIMAX = "MiniMax-M3.1-Flash"
# Task-card sides are not model names. Deliberately pin both ends for tranche 1.
ROUTES = {"A": ("gpt_synthetic", CODEX, MINIMAX), "B": ("claude_synthetic", MINIMAX, CODEX)}
RESULT_FIELDS = {"id", "review_type", "reviewer_model", "packet_sha256", "prediction", "disposition"}
SOURCE_HINT = re.compile(r"gpt|claude|codex|minimax|mvp-p3|proposed_label|generator_model|jev", re.I)
METADATA_HINT = re.compile(
    r"family_id|generation_batch|scenario|propos(?:al|ed)|prediction|label|review_status|packet_sha256"
    r"|input_fingerprint|\.jsonl?\b|[a-z]:[\\/]|(?:^|\s)(?:\.{0,2}/|\\\\)|\b[bB]-[0-9a-f]{20}\b",
    re.I,
)


def _jsonl(rows):
    return "".join(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False,
                              separators=(",", ":")) + "\n" for row in rows).encode("utf-8")


def _manifest_bytes(manifest):
    return (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _checked(candidates, *, fresh=False):
    if isinstance(candidates, list):  # In-memory review fixtures.
        rows = candidates
    else:
        from .p3_intake import read_reviewable
        rows = read_reviewable(Path(candidates))
    reserved = Reserved(exclusions())
    groups = defaultdict(list)
    inputs, ids = set(), set()
    revisions = None
    packets = {slot: [] for slot in ROUTES}
    if fresh and any(not isinstance(row, dict) or set(row) != REVIEW | {"partition", "input_fingerprint"}
                     for row in rows):
        raise ValueError("unexpected reviewable fields")
    for row in rows:
        slot = next((s for s, route in ROUTES.items() if route[:2] == (
            row.get("source"), row.get("generator_model"))), None)
        if (row.get("source") == "claude_synthetic" and row.get("generator_model") == SUPPLEMENT
                and re.fullmatch(r"mvp-p3claude2[5-8]-01-[23]", row["id"])):
            slot = "B"
        elif row.get("source") == "claude_synthetic" and row.get("generator_model") == SUPPLEMENT:
            from .p3_revision import revised_rows
            if revisions is None:
                revisions = revised_rows()
            if revisions.get(row["id"]) == row:
                slot = "B"
        if (slot is None or row.get("review_status") != "pending"
                or row.get("partition") != "train-v1" or row.get("proposed_label") not in LABELS
                or row.get("risk_trigger") is not None
                or row.get("risk_review_status") != "not_assessed"
                or row.get("input_fingerprint") != input_fingerprint(row)):
            raise ValueError("candidate source, status, partition or fingerprint mismatch")
        state = blind_request(row)["state"]  # Validates nested keys, disposition, policy and labels.
        check_dialogue(row)
        reserved.reject(row)
        if SOURCE_HINT.search(json.dumps(state, ensure_ascii=False)):
            raise ValueError("possible source hint in blind input")
        if fresh:
            for text in [state["user_input"], *(h["content"] for h in state["history"])]:
                value = unicodedata.normalize("NFKC", text).casefold()
                if (SOURCE_HINT.search(value) or LABEL_TEXT.search(value) or METADATA_HINT.search(value)
                        or row["scenario"].casefold() in value):
                    raise ValueError("possible metadata hint in blind input")
        key = duplicate_key(row)
        if key in inputs or row["id"] in ids:
            raise ValueError("duplicate candidate/input")
        inputs.add(key)
        ids.add(row["id"])
        groups[row["family_id"]].append(row)
        packets[slot].append((state, row))

    for family, group in groups.items():
        if ({r["id"] for r in group} != {f"{family}-{i}" for i in (1, 2, 3)}
                or len({(r["source"], r["scenario"], r["proposed_label"]) for r in group}) != 1):
            raise ValueError("incomplete or mixed family")
    return rows, packets


def _snapshot(candidates):
    if not isinstance(candidates, list):
        path = Path(candidates).with_name("manifest.json")
        if strict_json(path.read_text(encoding="utf8")).get("schema") != "p3-intake-v1":
            raise ValueError("use issue and collect for versioned admissions")
    rows, checked = _checked(candidates)
    packets = {slot: {} for slot in ROUTES}
    for slot, group in checked.items():
        for state, row in group:
            uid = ticket(row)
            if any(uid in index for index in packets.values()):
                raise ValueError("duplicate ticket")
            packets[slot][uid] = ({"id": uid, **state}, row)

    manifest = {
        "schema": "project03-cross-review-v1", "policy_version": POLICY_VERSION,
        "policy_sha256": sha256(Path(__file__).with_name("policy.json").read_bytes()).hexdigest(),
        "candidates_sha256": sha256(_jsonl(sorted(rows, key=lambda r: r["id"]))).hexdigest(),
        "review_type": "agent_review", "reviewer_identity": "declared_only", "packets": {},
    }
    data = {}
    for slot, index in packets.items():
        if not index:
            raise ValueError("expected reviewable candidates from both sides")
        data[slot] = _jsonl(index[uid][0] for uid in sorted(index))
        source, _, reviewer = ROUTES[slot]
        models = sorted({row["generator_model"] for _, row in index.values()})
        manifest["packets"][slot] = {
            "source": source, "generator_model": models[0] if len(models) == 1 else None,
            "generator_models": models, "reviewer_model": reviewer,
            "rows": len(index), "sha256": sha256(data[slot]).hexdigest(),
        }
    return manifest, data, packets


def prepare(candidates, output):
    """Build separate anonymous, label-order-independent files. Never overwrite a prior run."""
    manifest, data, _ = _snapshot(candidates)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for slot, content in data.items():
        (output / f"{slot}.jsonl").write_bytes(content)
    (output / "manifest.json").write_bytes(_manifest_bytes(manifest))
    return manifest


def _fresh_snapshot(candidates, slot, reviewer_model, size, admitted_only, nonce):
    """Recreate one randomized issuance from the coordinator's sealed nonce."""
    if slot not in ("A", "B") or reviewer_model not in ((MINIMAX, CODEX) if slot == "A" else (CODEX,)):
        raise ValueError("unsupported review route")
    if type(size) is not int or size < 1 or type(admitted_only) is not bool:
        raise ValueError("invalid packet size or scope")
    if not isinstance(nonce, str) or not re.fullmatch(r"[0-9a-f]{64}", nonce):
        raise ValueError("invalid issue nonce")
    rows, checked = _checked(candidates, fresh=True)
    selected = checked[slot]
    if isinstance(candidates, list):
        if admitted_only:
            raise ValueError("admitted-only scope requires a verified intake path")
    else:
        from .p3_intake import read_admitted
        admitted = read_admitted(Path(candidates).with_name("admitted.jsonl"))
        indexed = {row["id"]: row for row in rows}
        if any(indexed.get(r["id"]) != r for r in admitted):
            raise ValueError("admission does not match reviewable intake")
        ids = {r["id"] for r in admitted}
        if not admitted_only and any(row["id"] not in ids for _, row in selected):
            raise ValueError("reviewable includes held rows; use --admitted-only or a current intake")
        selected = [(state, row) for state, row in selected if row["id"] in ids]
    if not selected:
        raise ValueError("no reviewable rows in requested scope")
    rules = _manifest_bytes({k: POLICY[k] for k in ("version", "labels", "rules")})
    models = sorted({row["generator_model"] for _, row in selected})
    meta = {
        "schema": "project03-agent-review-v2", "nonce": nonce, "slot": slot,
        "size": size, "admitted_only": admitted_only, "rows": len(selected),
        "review_type": "agent_review", "reviewer_model": reviewer_model,
        "reviewer_identity": "declared_only", "context_isolation": "requires_external_verification",
        "generator_models": models, "same_model": reviewer_model in models,
        "cross_model": reviewer_model not in models, "fixture": isinstance(candidates, list),
        "policy_version": POLICY_VERSION, "rules_sha256": sha256(rules).hexdigest(),
        "candidates_sha256": sha256(_jsonl(sorted(rows, key=lambda row: row["id"]))).hexdigest(),
    }
    # Sorting fresh pseudorandom tickets shuffles across all families and batches.
    # Domain separation keeps the envelope IDs unrelated to any ticket or slot.
    key = hmac.digest(bytes.fromhex(nonce), _manifest_bytes(meta), "sha256")

    def opaque(name):
        return hmac.digest(key, name.encode("utf8"), "sha256").hex()[:24]

    indexed = {opaque("ticket/" + row["id"]): (state, row) for state, row in selected}
    if len(indexed) != len(selected):
        raise ValueError("ticket collision")
    ordered = sorted(indexed)
    packets, files, mapping = {}, {}, {}
    for start in range(0, len(ordered), size):
        code = opaque(f"packet/{start}")
        if code in packets:
            raise ValueError("packet collision")
        items = {uid: indexed[uid] for uid in ordered[start:start + size]}
        data = _jsonl({"id": uid, **state} for uid, (state, _) in items.items())
        files[code] = {"items.jsonl": data, "rules.json": rules}
        packets[code] = {"sha256": sha256(data).hexdigest(), "rows": len(items),
                         "reviewer_model": reviewer_model}
        mapping[code] = items
    return {**meta, "packets": packets}, files, mapping


def _sealed(manifest, mapping):
    return _manifest_bytes({**manifest, "mapping": {
        code: {uid: row["id"] for uid, (_, row) in items.items()}
        for code, items in mapping.items()
    }})


def issue(candidates, output, slot, size=50, reviewer_model=None, admitted_only=False):
    """Create one new issue. Hand out only one opaque subdirectory per reviewer."""
    if reviewer_model is None and slot in ROUTES:
        reviewer_model = ROUTES[slot][2]
    manifest, files, mapping = _fresh_snapshot(
        candidates, slot, reviewer_model, size, admitted_only, secrets.token_hex(32))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "private").mkdir()
    (output / "private/manifest.json").write_bytes(_sealed(manifest, mapping))
    for code, contents in files.items():
        folder = output / "public" / code
        folder.mkdir(parents=True)
        for name, data in contents.items():
            (folder / name).write_bytes(data)
    return {k: v for k, v in manifest.items() if k != "nonce"}


def _verified(candidates, packet):
    packet = Path(packet)
    manifest, data, packets = _snapshot(candidates)
    saved = (packet / "manifest.json").read_bytes()
    if saved != _manifest_bytes(manifest) or any(
        (packet / f"{s}.jsonl").read_bytes() != content for s, content in data.items()
    ):
        raise ValueError("stale or modified packet, policy, manifest or candidates")
    return manifest, packets


def _verify_issue(candidates, packet):
    saved = (packet / "private/manifest.json").read_bytes()
    config = strict_json(saved.decode("utf8"))
    manifest, files, mapping = _fresh_snapshot(
        candidates, config.get("slot"), config.get("reviewer_model"), config.get("size"),
        config.get("admitted_only"), config.get("nonce"))
    if saved != _sealed(manifest, mapping):
        raise ValueError("stale or modified issue, mapping, policy or candidates")
    public = packet / "public"
    if public.is_symlink() or {p.name for p in public.iterdir()} != files.keys():
        raise ValueError("unexpected public packet inventory")
    for code, contents in files.items():
        folder = public / code
        if (folder.is_symlink() or not folder.is_dir()
                or {p.name for p in folder.iterdir()} != contents.keys()
                or any((folder / name).is_symlink() or not (folder / name).is_file()
                       or (folder / name).read_bytes() != data for name, data in contents.items())):
            raise ValueError("modified public packet or rules")
    del manifest["nonce"]
    return manifest, mapping


def _envelope(raw):
    receipt = strict_json(raw.decode("utf8"))
    if (set(receipt) != {"packet_sha256", "reviewer_model", "answers"}
            or not isinstance(receipt["answers"], list)):
        raise ValueError("invalid review envelope")
    for answer in receipt["answers"]:
        if not isinstance(answer, dict) or set(answer) != {"id", "prediction", "disposition"}:
            raise ValueError("unexpected review answer fields")
        yield {**answer, "review_type": "agent_review", "reviewer_model": receipt["reviewer_model"],
               "packet_sha256": receipt["packet_sha256"]}


def _read_results(path, meta, index, *, envelope=False):
    raw = Path(path).read_bytes()
    answers = {}
    results = _envelope(raw) if envelope else map(strict_json, raw.decode("utf8").splitlines())
    for number, result in enumerate(results, 1):
        if (not isinstance(result, dict) or set(result) != RESULT_FIELDS
                or not isinstance(result["id"], str) or result["id"] not in index
                or result["id"] in answers or result["review_type"] != "agent_review"
                or result["reviewer_model"] != meta["reviewer_model"]
                or result["packet_sha256"] != meta["sha256"]):
            raise ValueError(f"invalid result, duplicate ticket or wrong reviewer/packet at line {number}")
        action, label = result["disposition"], result["prediction"]
        if not ((action == "classify" and label in LABELS)
                or (action in ("clarify", "high_risk") and label is None)):
            raise ValueError(f"invalid disposition/prediction at line {number}")
        answers[result["id"]] = result
    if answers.keys() != index.keys():
        raise ValueError("missing review results")

    reviews = []
    for uid, result in sorted(answers.items()):
        row = index[uid][1]
        reviews.append({
            "id": row["id"], "family_id": row["family_id"], "blind_id": uid,
            "input_fingerprint": row["input_fingerprint"], "policy_version": POLICY_VERSION,
            "source": row["source"], "generator_model": row["generator_model"],
            "proposed_label": row["proposed_label"], "review_type": "agent_review",
            "reviewer_model": result["reviewer_model"], "packet_sha256": meta["sha256"],
            "agent_prediction": result["prediction"], "agent_disposition": result["disposition"],
            "agrees": result["prediction"] == row["proposed_label"], "review_status": "pending",
        })
    return reviews, sha256(raw).hexdigest()


def _stats(reviews):
    count = len(reviews)
    agreed = sum(r["agrees"] for r in reviews)
    return {
        "rows": count, "agreed": agreed, "disagreements": count - agreed,
        "proposal_agreement": agreed / count,
        "dispositions": dict(Counter(r["agent_disposition"] for r in reviews)),
        "proposal_to_review": dict(Counter(
            f"{r['proposed_label']}->{r['agent_prediction'] or r['agent_disposition']}" for r in reviews)),
    }


def collect(candidates, packet, results, output, allow_partial=False):
    """Validate all returned shards before recording pending agent reviews.

    Partial mode allows missing shards, never missing or repeated tickets within
    a shard. Re-collect the complete returns directory into a NEW output later.
    """
    packet, results, output = Path(packet), Path(results), Path(output)
    if (output.resolve().is_relative_to((packet / "public").resolve())
            or output.resolve().is_relative_to(results.resolve())):
        raise ValueError("review output must stay separate from handouts and raw returns")
    manifest, mapping = _verify_issue(candidates, packet)
    reviews, receipts = [], {}
    for path in sorted(results.iterdir()):
        code = path.stem
        if (path.is_symlink() or not path.is_file() or path.suffix not in (".json", ".jsonl")
                or code not in mapping or code in receipts):
            raise ValueError("foreign, invalid or repeated return file")
        rows, digest = _read_results(path, manifest["packets"][code], mapping[code],
                                     envelope=path.suffix == ".json")
        receipts[code] = {"result_sha256": digest, **_stats(rows)}
        reviews.extend({**r, "same_model": manifest["same_model"], "cross_model": manifest["cross_model"],
                        "fixture": manifest["fixture"]} for r in rows)
    missing = sorted(mapping.keys() - receipts.keys())
    if not reviews or (missing and not allow_partial):
        raise ValueError("missing review returns")
    summary = {
        **manifest, "issued": manifest["rows"], **_stats(reviews), "receipts": receipts,
        "missing_packets": missing, "issue_complete": not missing, "pending": len(reviews),
        "independent_accuracy": None, "human_approved": 0, "teacher_pseudo": 0,
        "teacher_consensus": 0, "trainable": 0,
    }
    return _write_reviews(output, reviews, summary)


def _write_reviews(output, reviews, summary):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "reviews.jsonl", reviews)
    write_jsonl(output / "disagreements.jsonl", [r for r in reviews if not r["agrees"]])
    write_json(output / "summary.json", summary)
    return summary


def validate(candidates, packet, slot, results):
    """Check a complete single return independently, without accepting any labels."""
    manifest, packets = _verified(candidates, packet)
    reviews, digest = _read_results(results, manifest["packets"][slot], packets[slot])
    return {"slot": slot, "review_type": "agent_review", "result_sha256": digest, **_stats(reviews)}


def partial(candidates, packet, slot, results, output):
    """File a single reviewer's results without inventing the other return."""
    manifest, packets = _verified(candidates, packet)
    reviews, digest = _read_results(results, manifest["packets"][slot], packets[slot])
    summary = {**manifest, **_stats(reviews), "slot": slot, "missing_slots": sorted(set(ROUTES) - {slot}),
               "result_sha256": digest, "pending": len(reviews), "independent_accuracy": None,
               "human_approved": 0, "teacher_pseudo": 0, "complete": False}
    return _write_reviews(output, reviews, summary)


def merge(candidates, packet, a, b, output):
    """Fail closed before writing anything if either reviewer supplied invalid results."""
    manifest, packets = _verified(candidates, packet)
    reviews, by_slot = [], {}
    for slot, path in (("A", a), ("B", b)):
        rows, digest = _read_results(path, manifest["packets"][slot], packets[slot])
        by_slot[slot] = {"result_sha256": digest, **_stats(rows)}
        reviews.extend(rows)
    summary = {
        **manifest, **_stats(reviews), "by_slot": by_slot, "pending": len(reviews),
        "independent_accuracy": None, "human_approved": 0, "teacher_pseudo": 0,
    }
    return _write_reviews(output, reviews, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, paths in (
        ("prepare", ("candidates", "output")),
        ("issue", ("candidates", "output")),
        ("collect", ("candidates", "packet", "results", "output")),
        ("validate", ("candidates", "packet", "results")),
        ("partial", ("candidates", "packet", "results", "output")),
        ("merge", ("candidates", "packet", "a", "b", "output")),
    ):
        sub = commands.add_parser(command)
        for name in paths:
            sub.add_argument("--" + name, required=True, type=Path)
        if command in ("validate", "partial", "issue"):
            sub.add_argument("--slot", required=True, choices=ROUTES)
        if command == "issue":
            sub.add_argument("--size", type=int, default=50)
            sub.add_argument("--reviewer-model", choices=(CODEX, MINIMAX))
            sub.add_argument("--admitted-only", action="store_true")
        if command == "collect":
            sub.add_argument("--allow-partial", action="store_true")
    kwargs = vars(parser.parse_args())
    func = {"prepare": prepare, "issue": issue, "collect": collect, "validate": validate,
            "partial": partial, "merge": merge}[kwargs.pop("command")]
    print(json.dumps(func(**kwargs), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
