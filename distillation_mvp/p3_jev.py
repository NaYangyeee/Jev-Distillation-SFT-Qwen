"""Offline Project 03 JEV planning and E1+ export. No transport or API keys."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .contract import LABELS, POLICY_VERSION, input_fingerprint
from .dataset import _load_snapshot, _publish
from .p3_consensus import evidence_sha256
from .p3_dataset import E1, ROOT, _sft
from .p3_guard import MODELS, PINS, Reserved, check_dialogue, exclusions, strict_rows
from .p3_intake import SUPPLEMENT, read_admitted
from .p3_packets import write_packets
from .p3_providers import _jev_record, blind_request, validate_record
from .teacher import CollectionConfig, Collector, mock_response, nonnegative_decimal
from .training_runtime import sha256


# Original Project 02 releases. Do not silently rebase a plan onto a new E1 or prompt.
E1_DIGEST = PINS["data/E1/manifest.json"]
POLICY_DIGEST = PINS["policy.json"]
BATCH_SIZE = 50
# Collector input only. teacher_request sends just the three state fields and shared policy.
FIELDS = ("id", "source", "policy_version", "disposition", "input_fingerprint",
          "user_input", "history", "context")


def _target(path):
    resolved = Path(path).resolve()
    for root in (E1, ROOT / "eval"):
        if resolved.is_relative_to(root.resolve()):
            raise ValueError("never write inside E1 or frozen evaluation")
    return Path(path)


def _check(rows):
    if not rows:
        raise ValueError("empty admission")
    reserved = Reserved(exclusions())  # Also verifies the pinned manifests, policy and index.
    ids, fingerprints = set(), set()
    families = Counter()
    revisions = None
    for row in rows:
        blind_request(row)
        check_dialogue(row)
        reserved.reject(row)
        fp = input_fingerprint(row)
        # read_admitted authenticates each variant against both immutable deliveries.
        # Preserve the original model on variant 1 and the supplement on variants 2/3.
        model = MODELS.get(row["source"].removesuffix("_synthetic"))
        if (row["source"] == "claude_synthetic" and row["id"].endswith(("-2", "-3"))
                and row.get("generation_batch") in ("p3claude25", "p3claude26", "p3claude27", "p3claude28")):
            model = SUPPLEMENT
        elif row.get("source") == "claude_synthetic" and row.get("generator_model") == SUPPLEMENT:
            from .p3_revision import revised_rows
            if revisions is None:
                revisions = revised_rows()
            if revisions.get(row["id"]) == row:
                model = SUPPLEMENT
        if (row.get("review_status") != "pending" or row.get("partition") != "train-v1"
                or row.get("risk_trigger", True) is not None or row.get("risk_review_status") != "not_assessed"
                or row.get("proposed_label") not in LABELS
                or row.get("source") not in ("gpt_synthetic", "claude_synthetic")
                or row.get("generator_model") != model
                or row.get("input_fingerprint") != fp or fp in fingerprints or row["id"] in ids
                or {"label", "final_label", "label_state", "prediction", "teachers", "messages"} & row.keys()):
            raise ValueError("expected unique, unlabelled, admitted training candidates")
        ids.add(row["id"])
        fingerprints.add(fp)
        families[row["family_id"]] += 1
    if set(families.values()) != {3}:
        raise ValueError("incomplete generation-v1 family")


def _smoke(rows):
    # Stratify on proposals strictly for coverage. No proposal is written to a request.
    chosen, families, sources = [], set(), set()
    for label in (*LABELS, None):
        options = [r for r in rows if r["family_id"] not in families
                   and (label is None or r["proposed_label"] == label)]
        if not options:
            raise ValueError("five distinct families and all four proposals required for smoke")
        row = min(options, key=lambda r: (
            r["source"] in sources, not r["history"] if label is None else False,
            "asr" not in r["tags"] if label is None else False, r["input_fingerprint"]))
        chosen.append(row)
        families.add(row["family_id"])
        sources.add(row["source"])
    return sorted(chosen, key=lambda r: r["input_fingerprint"])


def prepare(rows, digest, output):
    """One disjoint queue, not a smoke subset counted again in the main batches."""
    _check(rows)
    smoke = _smoke(rows)
    used = {r["id"] for r in smoke}
    rest = sorted((r for r in rows if r["id"] not in used), key=lambda r: r["input_fingerprint"])
    groups = {"smoke.jsonl": smoke}
    for start in range(0, len(rest), BATCH_SIZE):
        groups[f"batch-{start // BATCH_SIZE + 1:03d}.jsonl"] = rest[start:start + BATCH_SIZE]
    files = {name: [{k: r[k] for k in FIELDS} for r in group] for name, group in groups.items()}
    return _publish(_target(output), files, {
        "kind": "p3_jev_offline_plan", "admission_sha256": digest, "policy_sha256": POLICY_DIGEST,
        "e1_manifest_sha256": E1_DIGEST, "requested_model": "jev", "live_attempts": 0,
        "authorized_attempts": 0, "concurrency": 1, "max_rate_retries": 0,
        "execution_order": list(files), "smoke_attempts": len(smoke), "expansion_attempts": len(rest),
        "distinct_inputs": len(rows), "families": len({r["family_id"] for r in rows}),
        "generator_models": dict(Counter(r["generator_model"] for r in rows)),
        "cost_basis": "E1 observed 1080 credits / 1080 requests (9d54261:distillation_mvp/README.md). "
                      "Reconfirm pricing before approval. No currency conversion assumed.",
        "estimated_credits_no_retries": len(rows), "fiat_cost": None,
        "approval": "Separate smoke and expansion approvals. Each new attempt consumes budget.",
        "resume": "Same fresh P3 ledger across batches. Reuse valid fingerprints. Reconcile uncertain charges first.",
        "training_gate": "Require three matching teacher records or a bound Nayang adjudication.",
    })


def _read(path, loader):
    digest = sha256(path)
    rows = list(loader(path))
    if sha256(path) != digest:
        raise ValueError("input changed while reading")
    return rows, digest


def pending_queue(admitted, directory):
    """Verify the immutable plan and index each local collector row exactly once."""
    receipt = directory / "manifest.json"
    if admitted.name != "admitted.jsonl" or not receipt.is_file():
        raise ValueError("expected admitted.jsonl and an existing JEV plan")
    rows, digest = _read(admitted, read_admitted)
    plan = prepare(rows, digest, directory)
    pending = []
    for name in plan["execution_order"]:
        batch, checksum = _read(directory / name, strict_rows)
        if checksum != plan["outputs"][name]["sha256"]:
            raise ValueError("JEV batch changed while indexing")
        for line, row in enumerate(batch, 1):
            pending.append({"id": row["id"], "input_fingerprint": row["input_fingerprint"],
                            "phase": "smoke" if name == "smoke.jsonl" else "expansion",
                            "batch": name, "line": line})
    return plan, pending


def estimate(plan, *, credits_per_request=None, cost_per_credit=None, currency=None):
    """A pre-collection estimate for the complete queue. Never reads a live ledger."""
    rate = nonnegative_decimal(1 if credits_per_request is None else credits_per_request)
    price = nonnegative_decimal(cost_per_credit)
    if rate is None or rate <= 0:
        raise ValueError("credits per request must be positive and finite")
    if cost_per_credit is not None or currency is not None:
        if price is None or price <= 0 or not re.fullmatch("[A-Z]{3}", currency or ""):
            raise ValueError("supply both a positive cost per credit and a three-letter currency code")

    def subtotal(attempts):
        credits = rate * attempts
        return {"requests": attempts, "credits": str(credits),
                "fiat_cost": str(credits * price) if price is not None else None}

    return {
        "basis": plan["cost_basis"] if credits_per_request is None else "operator-supplied estimate",
        "credits_per_request": str(rate), "currency": currency,
        "cost_per_credit": str(price) if price is not None else None,
        "scope": "JEV only. Assumes no cached results or retries. Each started attempt consumes budget.",
        "smoke": subtotal(plan["smoke_attempts"]), "expansion": subtotal(plan["expansion_attempts"]),
        "total": subtotal(plan["distinct_inputs"]),
        "batches": [{"file": name, **subtotal(plan["outputs"][name]["rows"])}
                    for name in plan["execution_order"]],
        "authorized_attempts": 0, "max_rate_retries": 0, "concurrency": 1,
        "approval": "先核实实际单价和费用上限，冒烟与扩量分别审批。--budget 只限制单次运行的请求尝试数。",
        "resume": [
            "每个计划共用一个独立追加式 JEV 账本。历史 E1、其他计划和 Mock 账本分开保存。",
            "先用 p3_jev verify 检查批次，再用 audit 对账。核对 ID、指纹、策略、模型版本和原始响应。",
            "只复用有效成功记录。失败、未闭合请求、截断或扣费不明时暂停核实，禁止换账本重发。",
            "按 execution_order 从未完成批次继续。每次 --budget 不超过该批未发数及剩余授权次数，重试另批。",
        ],
    }


def rehearse(directory, plan, output):
    """Reopen the same temporary mock ledger for each batch and on replay."""
    reports = []
    with TemporaryDirectory() as temp:
        ledger = Path(temp) / "jev_mock.jsonl"
        for phase in ("first", "resume"):
            for name in plan["execution_order"]:
                rows, digest = _read(directory / name, strict_rows)
                if digest != plan["outputs"][name]["sha256"]:
                    raise ValueError("batch changed during rehearsal")
                cfg = CollectionConfig("jev_mock", "jev", len(rows), 1, max_rate_retries=0)
                result = Collector(cfg, ledger, mock_response).run(rows)
                if (result["live_attempts_this_run"] or result["selected_candidate_statuses"] != {"ok": len(rows)}
                        or result["attempts_this_run"] != (len(rows) if phase == "first" else 0)):
                    raise ValueError("unexpected mock status, duplicate input or cache miss")
                reports.append({"phase": phase, "batch": name, "rows": len(rows),
                                "mock_attempts": result["attempts_this_run"],
                                "cumulative_mock_attempts": result["attempts_in_ledger"]})
    return _publish(_target(output), {"batches.jsonl": reports}, {
        "kind": "p3_jev_mock_rehearsal", "plan_sha256": sha256(directory / "manifest.json"),
        "source": "jev_mock", "live_attempts": 0, "training_rows": 0,
        "first_attempts": sum(r["mock_attempts"] for r in reports if r["phase"] == "first"),
        "resume_attempts": sum(r["mock_attempts"] for r in reports if r["phase"] == "resume"),
    })


def inspect_ledger(rows, events):
    """Inspect a dedicated live ledger in memory, without truncating an interrupted tail."""
    expected = {r["id"]: r["input_fingerprint"] for r in rows}
    ready, issues, open_attempts = {}, {}, {}
    attempts = 0
    for event in events:
        key = event.get("id")
        if (key not in expected or event.get("input_fingerprint") != expected[key]
                or event.get("source") != "jev_live" or event.get("requested_model") != "jev"
                or event.get("policy_version") != POLICY_VERSION):
            raise ValueError("foreign ledger, mock, model, fingerprint or policy")
        if event.get("event") == "attempt_started":
            if key in open_attempts or key in ready or event.get("collection_status") != "pending":
                raise ValueError("duplicate or malformed attempt")
            open_attempts[key] = event["retry"]
            attempts += 1
            continue
        if (event.get("event") != "attempt_finished" or key not in open_attempts
                or event.get("retry") != open_attempts.pop(key)):
            raise ValueError("unpaired teacher result")
        record = _jev_record(event, expected[key])
        raw = event.get("raw_response")
        data = raw.get("data") if isinstance(raw, dict) else None
        if validate_record(record) and not (isinstance(data, dict) and data.get("error")):
            ready[key] = record
            issues.pop(key, None)
        else:
            reason = record["error"]
            issues[key] = reason if isinstance(reason, str) and reason else "invalid_jev_result"
    if len({r["model_version"] for r in ready.values()}) > 1:
        raise ValueError("JEV model version drift within plan")
    issues.update({k: "attempt_pending" for k in open_attempts})
    unresolved = [{"id": k, "input_fingerprint": fp, "error": issues.get(k, "uncollected")}
                  for k, fp in expected.items() if k not in ready]
    return ready, unresolved, attempts


def _e1_train():
    if sha256(E1 / "manifest.json") != E1_DIGEST:
        raise ValueError("E1 manifest changed")
    manifest = json.loads((E1 / "manifest.json").read_text(encoding="utf-8"))
    original, digest = _load_snapshot(E1 / "train.jsonl")
    if (digest != manifest["outputs"]["train.jsonl"]["sha256"] or len(original) != 999
            or manifest["policy_version"] != POLICY_VERSION):
        raise ValueError("E1 train changed")
    return original, digest, manifest["frozen_eval_sha256"]


def _new_sft(rows, accepted, ready):
    index = {r["id"]: r for r in accepted}
    expected = {r["id"] for r in rows}
    if len(index) != len(accepted) or set(index) != expected or set(ready) != expected:
        raise ValueError("complete, unique JEV and three-teacher evidence required for every planned row")
    additions = []
    for row in rows:
        key = row["id"]
        record = index[key]
        if (any(record.get(k) != v or k not in record for k, v in row.items())
                or not isinstance(record.get("teachers"), dict)
                or record["teachers"].get("jev") != ready[key]
                or (record.get("status") == "human_adjudicated"
                    and record.get("evidence_sha256") != evidence_sha256(record))):
            raise ValueError("accepted row differs from admission, live ledger or adjudication evidence")
        # Revalidates the raw answers, unanimity or Nayang decision, and excludes fixtures.
        additions.append(_sft(record, allow_fixture=False))
    for provider in ("jev", "gpt", "claude"):
        if len({r["teachers"][provider]["model_version"] for r in accepted}) != 1:
            raise ValueError(f"{provider} model version drift within admissions")
    return additions


def export(rows, accepted, ready, output, receipts):
    """Keep all 999 historic targets in order. Only the extension requires P3 evidence."""
    _check(rows)
    old, digest, frozen_hash = _e1_train()
    new = _new_sft(rows, accepted, ready)
    for field in ("id", "family_id", "input_fingerprint"):
        if {r[field] for r in old} & {r[field] for r in new}:
            raise ValueError(f"E1 overlap: {field}")
    train = old + new
    return _publish(_target(output), {"train.jsonl": train}, {
        **receipts, "kind": "p3_sft", "arm": "E1+", "version": "E1plus-v1",
        "e1_train_sha256": digest, "e1_manifest_sha256": E1_DIGEST, "frozen_eval_sha256": frozen_hash,
        "extension_rows": len(new), "state_counts": {"train": dict(Counter(r["label_state"] for r in train))},
        "label_counts": {"train": dict(Counter(r["messages"][2]["content"] for r in train))},
    })


def run(args):
    rows, digest = _read(args.input, read_admitted)
    if args.command == "prepare":
        return prepare(rows, digest, args.output_dir)
    if not (args.plan / "manifest.json").is_file():
        raise ValueError("missing JEV plan manifest")
    # _publish accepts an existing directory only when every byte, including its manifest, matches.
    plan = prepare(rows, digest, args.plan)
    if args.command == "verify":
        return plan
    output = _target(args.output_dir)
    if args.command == "rehearse":
        return rehearse(args.plan, plan, output)
    if args.command == "packet":
        from .p3_guard import strict_json
        receipt = strict_json(args.input.with_name("manifest.json").read_text(encoding="utf8"))
        if receipt["schema"] != "p3-intake-v1":
            raise ValueError("use p3_blind issue for versioned admissions")
        return write_packets(rows, output, scope="train-v1")
    if not args.ledger.read_bytes().endswith(b"\n"):
        raise ValueError("empty or interrupted ledger; reconcile with the provider before resuming")
    events, ledger_hash = _read(args.ledger, strict_rows)
    ready, unresolved, attempts = inspect_ledger(rows, events)
    receipts = {"admission_sha256": digest, "plan_sha256": sha256(args.plan / "manifest.json"),
                "teacher_ledger_sha256": ledger_hash, "ledger_attempts": attempts}
    if args.command == "audit":
        return _publish(output, {"jev.jsonl": list(ready.values()), "unresolved.jsonl": unresolved}, {
            **receipts, "kind": "p3_jev_pending_consensus", "trainable_rows": 0,
            "issues": dict(Counter(r["error"] for r in unresolved)),
        })
    accepted, receipts["accepted_sha256"] = _read(args.accepted, strict_rows)
    return export(rows, accepted, ready, output, receipts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "verify", "rehearse", "packet", "audit", "export"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--input", required=True, type=Path, help="verified admitted.jsonl")
        if name != "prepare":
            cmd.add_argument("--plan", required=True, type=Path)
        if name != "verify":
            cmd.add_argument("--output-dir", required=True, type=Path)
        if name in ("audit", "export"):
            cmd.add_argument("--ledger", required=True, type=Path)
        if name == "export":
            cmd.add_argument("--accepted", required=True, type=Path, help="project03 resolve accepted.jsonl")
    try:
        report = run(parser.parse_args(argv))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(2, f"p3_jev: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
