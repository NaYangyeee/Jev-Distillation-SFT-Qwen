"""Owner-side audit only. Never run in a generation or review session.

Rebuild a text-free denylist, cross-check the historical split and optionally
recount the saved Project 02 predictions. No prompts or held-out labels emitted.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from .contract import POLICY_VERSION, input_fingerprint, render_user
from .p3_guard import (ROOT, E1, INDEX, check_pins, strict_json, strict_rows,
                       normalized_hash, scenario_hash)
from .training_runtime import sha256


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def indexed(path, count, expected=None):
    if expected:
        require(sha256(path) == expected, f"changed audit asset {path.name}")
    items = strict_rows(path)
    rows = {r["id"]: r for r in items}
    require(len(items) == len(rows) == count, f"count or duplicate ID in {path.name}")
    return rows


def build():
    check_pins()
    manifest = strict_json((E1 / "manifest.json").read_text(encoding="utf8"))
    frozen = strict_json((ROOT / "eval/manifest.json").read_text(encoding="utf8"))
    for name, receipt in manifest["outputs"].items():
        require(sha256(E1 / name) == receipt["sha256"], f"E1 changed: {name}")
    candidates = indexed(ROOT / "candidates/validated.jsonl", 1200, manifest["candidate_sha256"])
    require(manifest["frozen_eval_sha256"] == frozen["outputs"]["eval.jsonl"]["sha256"], "eval binding")
    train = indexed(E1 / "train.jsonl", 999)
    dev = indexed(E1 / "dev.jsonl", 9)
    evaluation = indexed(ROOT / "eval/eval.jsonl", 192, manifest["frozen_eval_sha256"])
    excluded, meta, families, seen = [], {}, {}, set()
    report = {"splits": {}, "digests": {}}
    for split, rows in (("train", train), ("dev", dev), ("eval", evaluation)):
        for key, item in rows.items():
            c = candidates[key]
            family = c["family_id"]
            require(key not in seen and families.setdefault(family, split) == split, "split leakage")
            seen.add(key)
            require(item["family_id"] == family and c["policy_version"] == item["policy_version"] == POLICY_VERSION
                    and input_fingerprint(c) == item["input_fingerprint"]
                    and render_user(c) == item["messages"][1]["content"], "split binding")
            if split == "train":
                require(c["source"] == "codex_synthetic", "E1 source")
                meta[key] = {k: c[k] for k in ("proposal", "disposition", "scenario", "tags", "generation_batch")}
            else:
                excluded.append({"id": key, "family_id": family, "split": split,
                                 "input_fingerprint": item["input_fingerprint"],
                                 "normalized_sha256": normalized_hash(c), "scenario_sha256": scenario_hash(c)})
        report["splits"][split] = {"rows": len(rows), "families": len({r["family_id"] for r in rows.values()})}
        if split != "eval":
            counts = Counter(r["messages"][2]["content"] for r in rows.values())
            require(counts == manifest["label_counts"][split] and all(
                r["label_state"] == "teacher_pseudo" and r["teacher_source"] == "jev_live" for r in rows.values()
            ), "teacher provenance or counts")
            report["splits"][split]["teacher_pseudo"] = dict(counts)
    require(seen == set(candidates), "incomplete E1 partition")
    require(Counter(r["evaluation_scope"] for r in evaluation.values()) == frozen["scope_counts"], "eval scope")
    ref = E1 / "teacher_eval_reference.jsonl"
    refs = indexed(ref, 72, "f8b7f10208e01c6d2f61e5b5b64ba4b5ade17e0fac52dce4d5425a3645fa117b")
    require(set(refs) == {k for k, r in evaluation.items() if r["evaluation_scope"] == "teacher_agreement"},
            "reference coverage")
    require(all(r["input_fingerprint"] == evaluation[k]["input_fingerprint"] and
                r["policy_version"] == POLICY_VERSION and r["format_valid"] and r["source"] == "jev_live"
                for k, r in refs.items()), "reference binding")
    report.update(scope=frozen["scope_counts"], family_overlap=0, reference_count=len(refs))
    for path in [E1 / "manifest.json", ROOT / "eval/manifest.json", ROOT / "eval/eval.jsonl",
                 ref, *(E1 / name for name in manifest["outputs"])]:
        report["digests"][path.relative_to(ROOT).as_posix()] = sha256(path)
    return {"excluded": excluded, "train_metadata": meta}, report, refs, evaluation


def recount(run, refs, evaluation):
    results = {}
    for arm, folder in (("E0", "ref-00"), ("E1", "ref-01")):
        d = run / folder
        metrics = strict_json((d / "metrics.json").read_text(encoding="utf8"))
        predictions = indexed(d / "predictions.jsonl", 192)
        require(set(predictions) == set(evaluation) and all(
            r["input_fingerprint"] == evaluation[k]["input_fingerprint"] for k, r in predictions.items()
        ), "prediction binding")
        n = sum(predictions[k]["parsed_label"] == r["prediction"] for k, r in refs.items())
        require(metrics["experiment"] == arm and metrics["teacher_agreement"]["agreement"] == n / len(refs),
                "teacher agreement differs from run")
        results[arm] = {"agree": n, "denominator": len(refs), "predictions_sha256": sha256(d / "predictions.jsonl"),
                        "metrics_sha256": sha256(d / "metrics.json"),
                        "independent_accuracy": metrics["independent_accuracy"]["accuracy"],
                        "independent_matches": metrics["independent_accuracy"]["matched"]}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index, report, refs, evaluation = build()
    require(index == strict_json(INDEX.read_text(encoding="utf8")), "split index differs from frozen snapshot")
    from .p3_guard import exclusions
    exclusions()
    report["index_sha256"] = sha256(INDEX)
    if args.run:
        report["saved_predictions"] = recount(args.run, refs, evaluation)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report["splits"]))


if __name__ == "__main__":
    main()
