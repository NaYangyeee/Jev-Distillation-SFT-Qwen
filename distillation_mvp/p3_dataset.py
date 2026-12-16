"""Immutable Project 03 SFT packages with separate evidence and model messages."""

from collections import Counter
import json
from pathlib import Path

from .contract import LABELS, input_fingerprint
from .dataset import _input_row, _load_frozen, _load_snapshot, _publish
from .validate import duplicate_key


ROOT = Path(__file__).resolve().parent
E1 = ROOT / "data" / "E1"


def _sft(row, *, allow_fixture):
    from .p3_consensus import verify_accepted

    verify_accepted(row, allow_fixture=allow_fixture)
    if row.get("disposition") != "classify" or row.get("status") not in (
        "teacher_consensus", "human_adjudicated"
    ):
        raise ValueError("SFT requires accepted classification rows")
    if row.get("sample_id") != row["id"] or row.get("input_fingerprint") != input_fingerprint(row):
        raise ValueError("SFT identity or input fingerprint mismatch")
    item = _input_row(row, row["input_fingerprint"])
    item["messages"].append({"role": "assistant", "content": row["final_label"]})
    # Only messages enter tokenization. The full record is retained for revalidation.
    return {**item, "label_state": row["status"],
            "teacher_source": "p3_fixture" if allow_fixture else "p3_three_teacher",
            "evidence": row}


def verify_sft(row, *, allow_fixture=False):
    """Reject a changed prompt, target, or provenance even after export."""
    fixture = row.get("teacher_source") == "p3_fixture"
    if fixture and not allow_fixture:
        raise ValueError("P3 fixture is restricted to validation")
    if not isinstance(row.get("evidence"), dict) or row != _sft(row["evidence"], allow_fixture=fixture):
        raise ValueError("P3 SFT does not match the accepted evidence")


def _check_partitions(train, dev):
    evaluation, eval_hash = _load_frozen(ROOT / "eval" / "eval.jsonl")
    manifest = json.loads((E1 / "manifest.json").read_text(encoding="utf-8"))
    if manifest["frozen_eval_sha256"] != eval_hash:
        raise ValueError("evaluation differs from E1")
    # The frozen blind file omits scenario names. Rejoin only for leakage checks.
    candidates, digest = _load_snapshot(ROOT / "candidates" / "validated.jsonl")
    if digest != manifest["candidate_sha256"]:
        raise ValueError("E1 candidates changed")
    canonical = {r["id"]: r for r in candidates}
    frozen = [canonical[r["id"]] for r in evaluation]
    ids, fingerprints, inputs = set(), set(), set()
    families, scenarios = {}, {}
    # Preserve historical split membership even when exporting a small subset.
    e1_ids, e1_inputs = {}, {}
    for split in ("train", "dev"):
        name = f"{split}.jsonl"
        original, digest = _load_snapshot(E1 / name)
        if digest != manifest["outputs"][name]["sha256"]:
            raise ValueError(f"E1 {split} changed")
        for item in original:
            row = canonical[item["id"]]
            e1_ids[row["id"]] = split
            e1_inputs[duplicate_key(row)] = split
            families[row["family_id"]] = scenarios[row["scenario"]] = split
    for split, rows in (("eval", frozen), ("dev", dev), ("train", train)):
        for row in rows:
            key, family, scenario = row["id"], row.get("family_id"), row.get("scenario")
            if row.get("source") in ("gpt_synthetic", "claude_synthetic") or "partition" in row:
                if row.get("partition") != f"{split}-v1":
                    raise ValueError(f"generated partition mismatch: {key}")
            normalized = duplicate_key(row)
            if e1_ids.get(key, split) != split or e1_inputs.get(normalized, split) != split:
                raise ValueError(f"E1 partition mismatch: {key}")
            if not isinstance(family, str) or not family.strip() or family != family.strip():
                raise ValueError("missing or invalid family_id")
            if families.setdefault(family, split) != split:
                raise ValueError(f"family_id crosses partitions: {family}")
            if scenario is not None:
                if not isinstance(scenario, str) or not scenario.strip() or scenario != scenario.strip():
                    raise ValueError("invalid scenario")
                if scenarios.setdefault(scenario, split) != split:
                    raise ValueError(f"scenario crosses partitions: {scenario}")
            fingerprint = input_fingerprint(row)
            if key in ids or fingerprint in fingerprints or normalized in inputs:
                raise ValueError(f"duplicate ID or input within or across partitions: {key}")
            ids.add(key)
            fingerprints.add(fingerprint)
            inputs.add(normalized)
    return eval_hash


def _align_e1(train, eval_hash):
    original, digest = _load_snapshot(E1 / "train.jsonl")
    manifest = json.loads((E1 / "manifest.json").read_text(encoding="utf-8"))
    receipt = manifest["outputs"]["train.jsonl"]
    if (digest != receipt["sha256"] or len(original) != 999 or len(original) != receipt["rows"]
            or manifest["frozen_eval_sha256"] != eval_hash):
        raise ValueError("E1 comparison assets changed")
    index = {row["id"]: row for row in train}
    if set(index) != {row["id"] for row in original} or len(train) != len(original):
        raise ValueError("E1-C requires all 999 original training IDs")
    aligned = [index[row["id"]] for row in original]
    for old, new in zip(original, aligned):
        if (any(old[k] != new[k] for k in ("input_fingerprint", "family_id", "policy_version"))
                or old["messages"][:2] != new["messages"][:2]
                or old["messages"][2]["content"] != new["evidence"]["teachers"]["jev"]["prediction"]):
            raise ValueError(f"E1 input, family, prompt or JEV label changed: {old['id']}")
    return original, aligned, digest


def export_dataset(accepted, dev, output, *, version, dev_version, compare_e1=False, allow_fixture=False):
    """Use a separately approved four-class dev set, never take dev from E1 train."""
    if not all(isinstance(v, str) and v.strip() for v in (version, dev_version)):
        raise ValueError("dataset version and dev_version are required")
    accepted, dev = list(accepted), list(dev)
    train = [_sft(row, allow_fixture=allow_fixture) for row in accepted]
    development = [_sft(row, allow_fixture=allow_fixture) for row in dev]
    if not train or {r["final_label"] for r in dev} != set(LABELS):
        raise ValueError("need nonempty train and dev covering all four final labels")
    eval_hash = _check_partitions(accepted, dev)
    output = Path(output)
    metadata = {
        "kind": "p3_fixture" if allow_fixture else "p3_sft",
        "version": version, "dev_version": dev_version, "frozen_eval_sha256": eval_hash,
        "compare_e1": compare_e1,
    }

    def publish(path, rows, arm):
        splits = {"train": rows, "dev": development}
        return _publish(path, {f"{k}.jsonl": values for k, values in splits.items()}, {
            **metadata, "arm": arm,
            "label_counts": {k: dict(Counter(r["messages"][2]["content"] for r in values))
                             for k, values in splits.items()},
            "state_counts": {k: dict(Counter(r["label_state"] for r in values))
                             for k, values in splits.items()},
            "families": {k: len({r["family_id"] for r in values}) for k, values in splits.items()},
        })

    if not compare_e1:
        return publish(output, train, version)
    original, train, metadata["e1_train_sha256"] = _align_e1(train, eval_hash)
    if output.exists() and (not output.is_dir() or
                            any(p.name not in ("E1-control", "E1-C") for p in output.iterdir())):
        raise ValueError("use a fresh comparison directory")
    return {"E1-control": publish(output / "E1-control", original, "E1-control"),
            "E1-C": publish(output / "E1-C", train, "E1-C")}
