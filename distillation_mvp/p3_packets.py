"""Reproducible Project 03 packets. Only requests/ is model-facing."""

from collections import Counter, defaultdict
from hashlib import sha256 as digest
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .contract import LABELS, POLICY, POLICY_VERSION, SYSTEM_PROMPT, input_fingerprint, load_jsonl, render_user
from .p3_providers import blind_request, from_jev
from .p3_guard import (MODELS, Reserved, check_dialogue, exclusions, normalized_hash, scenario_hash,
                       strict_json, strict_rows, train_pool)
from .training_runtime import sha256, read_json, write_json
from .validate import check, duplicate_key, write_jsonl

ROOT = Path(__file__).resolve().parent
E1 = ROOT / "data/E1"
LEDGER = ROOT / "runs/teacher_live.jsonl"
SEED = "jev-project03-pilot-v1"
GENERATORS = ("gpt", "claude")


def _rank(row):
    return digest(f"{SEED}:{row['id']}".encode()).digest()


def pilot(rows, labels):
    """Deterministic JEV-stratified sampler. No repeated family, no label-ordered shards."""
    selected, families = [], set()
    for label in LABELS:
        count = 0
        for row in sorted(rows, key=_rank):
            if labels[row["id"]] != label or row["family_id"] in families:
                continue
            selected.append(row)
            families.add(row["family_id"])
            count += 1
            if count == 25:
                break
        if count != 25:
            raise ValueError(f"insufficient distinct families for {label}")
    return sorted(selected, key=_rank)


def e1_inputs(ledger=LEDGER):
    manifest = read_json(E1 / "manifest.json")
    rows = train_pool()
    if sha256(ledger) != manifest["teacher_ledger_sha256"]:
        raise ValueError("original E1 ledger digest mismatch")
    if (manifest["policy_version"] != POLICY_VERSION
            or digest(SYSTEM_PROMPT.encode()).hexdigest() != manifest["system_prompt_sha256"]
            or sha256(ROOT / "policy.json") != read_json(ROOT / "reports/quality.json")["policy_sha256"]):
        raise ValueError("changed policy, do not reuse original labels")
    train = strict_rows(E1 / "train.jsonl")
    records = {r["sample_id"]: r for r in from_jev(rows, ledger)}
    for row, sft in zip(rows, train):
        teacher = records[row["id"]]
        if (row["family_id"] != sft["family_id"]
                or input_fingerprint(row) != sft["input_fingerprint"] or not teacher["format_valid"]
                or teacher["prediction"] != sft["messages"][2]["content"]
                or sft["messages"][1]["content"] != render_user(row)
                or sft["messages"][0]["content"] != SYSTEM_PROMPT):
            raise ValueError("E1 training input, split or teacher mismatch")
    return rows, records


def ticket(row):
    # The internal mvp-i01 / mvp-t01 IDs disclose the generator's planning stratum.
    return "b-" + input_fingerprint(row)[:20]


def _form(row, provider):
    return {"sample_id": ticket(row), "input_fingerprint": input_fingerprint(row),
            "policy_version": POLICY_VERSION, "provider": provider,
            "model_version": "", "raw_response": "", "usage": None}


def write_packets(rows, output, *, size=10, jev=None, scope, prior=()):
    if size < 1 or not rows or len({ticket(r) for r in rows}) != len(rows):
        raise ValueError("invalid packet size, empty or duplicate inputs")
    blocked = Reserved(exclusions())
    for row in rows:
        blocked.reject(row)
        check_dialogue(row)
    requests = [blind_request(row) for row in rows]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "private/candidates.jsonl", rows)
    if jev is not None:
        write_jsonl(output / "private/jev.jsonl", [jev[r["id"]] for r in rows])
    shards = []
    for i in range(0, len(rows), size):
        shard = f"part-{i // size + 1:04}.jsonl"
        # The operator keeps line-to-ticket metadata. One line per fresh conversation.
        path = output / "requests" / shard
        write_jsonl(path, requests[i:i + size])
        for provider in GENERATORS:
            write_jsonl(output / "forms" / provider / shard, [
                _form(row, provider) for row in rows[i:i + size]
            ])
        shards.append({"file": shard, "rows": len(rows[i:i + size]), "sha256": sha256(path)})
    if prior:
        write_jsonl(output / "private/pilot_accepted.jsonl", prior)
    report = {
        "carried": len(prior), "total": len(rows) + len(prior),
        "scope": scope, "policy_version": POLICY_VERSION, "policy_sha256": sha256(ROOT / "policy.json"),
        "count": len(rows), "families": len({r["family_id"] for r in rows}),
        "selection_seed": SEED if scope == "pilot100" else None,
        "jev_reused": len(rows) if jev is not None else 0,
        "jev_labels": dict(Counter(jev[r["id"]]["prediction"] for r in rows)) if jev else {},
        "original_e1_manifest_sha256": sha256(E1 / "manifest.json") if jev else None,
        "generator_sources": dict(Counter(r["source"] for r in rows)), "shards": shards,
        "files": {p.relative_to(output).as_posix(): sha256(p) for p in sorted(output.rglob("*.jsonl"))},
    }
    write_json(output / "manifest.json", report)
    return report


def read_packet(path):
    manifest = read_json(path / "manifest.json")
    if manifest["policy_version"] != POLICY_VERSION or sha256(ROOT / "policy.json") != manifest["policy_sha256"]:
        raise ValueError("policy has changed")
    actual = {p.relative_to(path).as_posix() for p in path.rglob("*.jsonl")}
    expected_jev = manifest["scope"] in ("pilot100", "E1-train999")
    if (set(manifest["files"]) != actual or ("private/jev.jsonl" in actual) != expected_jev
            or expected_jev != bool(manifest["jev_reused"])
            or ("private/pilot_accepted.jsonl" in actual) != (manifest["scope"] == "E1-train999")):
        raise ValueError("unexpected packet contents or JEV provenance")
    for name, expected in manifest["files"].items():
        if sha256(path / name) != expected:
            raise ValueError(f"packet modified: {name}. Fill in copies of forms outside this packet.")
    rows = strict_rows(path / "private/candidates.jsonl")
    blocked = Reserved(exclusions())
    for row in rows:
        blocked.reject(row)
        check_dialogue(row)
    requests = []
    for shard in manifest["shards"]:
        name = "requests/" + shard["file"]
        if name not in actual or manifest["files"][name] != shard["sha256"]:
            raise ValueError("undeclared or changed shard")
        requests.extend(load_jsonl(path / name))
    if len(rows) != manifest["count"] or len({ticket(r) for r in rows}) != len(rows):
        raise ValueError("candidate count or uniqueness mismatch")
    if requests != [blind_request(row) for row in rows]:
        raise ValueError("request payload differs from current candidates")
    return rows


def bundle_tasks(packet, output):
    """Local operator kits. No generation metadata, internal IDs or credentials in the blind kits."""
    rows = read_packet(packet)
    tasks = ROOT / "tasks"
    instructions = (tasks / "README.md").read_text(encoding="utf-8")
    blind, generation = instructions.split("## B　生成候选")
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for provider in GENERATORS:
        blind_archive = output / f"{provider}-blind.zip"
        with ZipFile(blind_archive, "x", compression=ZIP_DEFLATED) as archive:
            archive.writestr("README.md", f"# {provider} · {len(rows)} 条盲标操作说明\n\n"
                             "仅将规则和单条请求交给模型。包内 forms 为本供应方回填表。"
                             "在独立新会话标注，外发和付费须获授权。\n\n"
                             + "1. 逐行操作" + blind.split("1. 逐行操作", 1)[1])
            offset = 0
            for shard in read_json(packet / "manifest.json")["shards"]:
                name = shard["file"]
                forms = load_jsonl(packet / "forms" / provider / name)
                expected = rows[offset:offset + len(forms)]
                if (len(forms) != shard["rows"] or len(expected) != len(forms)
                        or any(form != _form(row, provider) for form, row in zip(forms, expected))):
                    raise ValueError("unsafe return form")
                payload = load_jsonl(packet / "requests" / name)
                if payload != [blind_request(r) for r in expected]:
                    raise ValueError("unsafe blind request")
                for folder, values in (("requests", payload), ("forms", forms)):
                    archive.writestr(f"{folder}/{name}", "".join(
                        json.dumps(item, ensure_ascii=False) + "\n" for item in values))
                offset += len(forms)
            if offset != len(rows):
                raise ValueError("incomplete blind bundle")
        gen_archive = output / f"{provider}-generation.zip"
        with ZipFile(gen_archive, "x", compression=ZIP_DEFLATED) as archive:
            archive.writestr("README.md", "# 生成候选\n\n只使用本方任务卡。按授权阶段执行，不在生成会话中盲标。\n"
                             + generation.replace("generation-v1/", ""))
            for name in (provider + ".jsonl", "policy.json"):
                archive.write(tasks / "generation-v1" / name, name)
        for kit in (blind_archive, gen_archive):
            with ZipFile(kit) as archive:
                if archive.testzip() is not None:
                    raise ValueError("invalid task bundle")
            hashes[kit.name] = sha256(kit)
    write_json(output / "sha256.json", hashes)
    return hashes


def prepare_e1(output, *, ledger=LEDGER, passed_pilot=None, size=10):
    from .p3_consensus import verify_accepted

    rows, records = e1_inputs(ledger)
    sample = pilot(rows, {key: rec["prediction"] for key, rec in records.items()})
    if passed_pilot is None:
        return write_packets(sample, output, size=size, jev=records, scope="pilot100")
    accepted = load_jsonl(passed_pilot)
    for row in accepted:
        verify_accepted(row)
        if row["teachers"]["jev"] != records.get(row["id"]):
            raise ValueError("pilot does not match the original JEV evidence")
    if len(accepted) != 100 or {(r["id"], r["input_fingerprint"]) for r in accepted} != {
            (r["id"], input_fingerprint(r)) for r in sample}:
        raise ValueError("expected the complete, reconciled pilot before expansion")
    carried = {row["id"] for row in accepted}
    pending = sorted((row for row in rows if row["id"] not in carried), key=_rank)
    return write_packets(pending, output, size=size, jev=records, scope="E1-train999", prior=accepted)


def generation_tasks():
    """Reserve distinct scenario families for shared dev before training expansion."""
    styles = ("口语省略", "历史目标切换", "错别字与语音转写", "先后顺序与多诉求",
              "代家人咨询", "简短追问", "业务阶段变化", "礼貌长句与干扰信息")
    for i, provider in enumerate(GENERATORS):
        for part in range(33):
            dev = part == 0
            yield {
                "generation_batch": f"p3{provider}{part:02}", "provider": provider,
                "partition": "dev-v1" if dev else "train-v1",
                "families_per_proposal": 1 if dev else 4, "variants_per_family": 3,
                "focus": ("服务台与就诊前准备" if i == 0 else "异地就医与代办") if dev
                         else styles[(part - 1 + 4 * i) % len(styles)],
                "perspective": ("患者本人", "陪诊人", "异地首次到院者", "复诊者")[(part - 1) // 8] if not dev else "新场景",
                "proposals": list(LABELS),
            }


def write_generation(output):
    output.mkdir(parents=True, exist_ok=False)
    tasks = list(generation_tasks())
    for provider in GENERATORS:
        write_jsonl(output / f"{provider}.jsonl", [t for t in tasks if t["provider"] == provider])
    write_json(output / "policy.json", {k: POLICY[k] for k in ("version", "labels", "rules")})
    return {"dev_candidates": 24, "train_candidates": 3072, "tasks": len(tasks)}


def _generation_path(path, partition, *, previous=False, fixture_root=None):
    """Allow task deliveries, isolated operator inboxes and temp test fixtures only."""
    path = Path(path).resolve()
    project = ROOT.parent
    if previous:
        # Exclude by metadata. Never reopen an older candidate/dev text file.
        if path.name != "classify.jsonl":
            raise ValueError("use classify.jsonl from a previous clean snapshot")
        path = path.with_name("exclusions.jsonl")
    if (fixture_root is not None and path.is_relative_to(Path(fixture_root).resolve())
            and not path.is_relative_to(project) and path.suffix == ".jsonl"):
        return path
    if path.is_relative_to(project):
        work = (ROOT / "runs/project-03").resolve()
        if previous and path.is_relative_to(work):
            return path
        if not previous and path.is_relative_to(work / "inbox" / partition) and path.suffix == ".jsonl":
            return path
        for side in GENERATORS:
            delivery = ROOT / "tasks/generation-v1/output" / side
            for name in ("train-v1-part1.jsonl", "train-v1-part2.jsonl", "hold/incomplete.jsonl"):
                if partition == "train-v1" and path == delivery / name:
                    return path
    raise ValueError("outside the generation allowlist; use the Project 03 partition inbox")


def _previous(row):
    return {"id": row["id"], "family_id": row["family_id"], "input_fingerprint": input_fingerprint(row),
            "normalized_sha256": normalized_hash(row), "scenario_sha256": scenario_hash(row)}


def clean_generation(paths, partition, output, *, exclude=(), fixture_root=None):
    """Reuse MVP validation and normalize provenance locally. Reject incomplete families as units."""
    tasks = {t["generation_batch"]: t for t in generation_tasks() if t["partition"] == partition}
    prior = train_pool()
    forbidden = exclusions()
    for path in exclude:
        forbidden.extend(strict_rows(_generation_path(path, partition, previous=True, fixture_root=fixture_root)))
    reserved = Reserved(forbidden)
    prior_families = {row["family_id"] for row in prior}
    seen = {duplicate_key(row) for row in prior}
    seen_scenarios = {scenario_hash(r) for r in prior}
    # Never let the older raw cleaner bypass tranche-level semantic quarantine.
    from .p3_intake import MIXED, as_raw, screen, _deliveries
    deliveries = _deliveries()
    _, verified = screen(deliveries)
    # A fresh ID may not bypass a rejected family's input, or reassign a
    # train candidate to another split. Keep the joint screen as authority.
    registered, _, challenges, _ = deliveries
    existing = Reserved([_previous(r) for r in registered + challenges])
    accepted = {r["id"]: r for r in verified["admitted.jsonl"]}
    withheld = {uid for rec in verified["quarantine.jsonl"] for uid in rec["ids"]}
    grouped, bad = defaultdict(list), []
    for path in paths:
        path = _generation_path(path, partition, fixture_root=fixture_root)
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            origin = {"file": path.name, "line": number, "sha256": digest(line.encode()).hexdigest()}
            try:
                raw = strict_json(line)
                if not isinstance(raw, dict):
                    raise ValueError("non_object")
                batch = raw["generation_batch"]
                task = tasks[batch]
                source = task["provider"] + "_synthetic"
                if not isinstance(raw.get("generator_model"), str) or not raw["generator_model"].strip():
                    raise ValueError("missing_generator_model")
                if raw["id"] not in accepted and raw["generator_model"] != MODELS[task["provider"]]:
                    raise ValueError("generator_provider_mismatch")
                disposition = raw["disposition"]
                if disposition not in ("classify", "clarify", "high_risk"):
                    raise ValueError("unknown_disposition")
                proposal = raw["proposal"]
                if ((disposition == "classify" and proposal not in LABELS)
                        or (disposition != "classify" and proposal is not None)):
                    raise ValueError("invalid_proposal")
                if set(raw) != {"id", "family_id", "generation_batch", "generator_model", "scenario",
                                "user_input", "history", "context", "proposal", "tags", "disposition"}:
                    raise ValueError("unexpected_fields")
                plan = {"proposal": proposal, "disposition": disposition}
                row, repairs = check({**raw, "source": source, "policy_version": POLICY_VERSION},
                                     batch, plan, source=source)
                row.update(partition=partition, repairs=repairs)
                check_dialogue(row)
                reserved.reject(row)
                if row["id"] not in accepted and row["id"] not in withheld:
                    existing.reject(row)
                if row["id"] in withheld:
                    raise ValueError("withheld_by_joint_screen")
                if row["id"] in accepted:
                    expected = as_raw(accepted[row["id"]])
                    if batch in {f"p3claude{i}" for i in range(25, 29)}:
                        expected["generator_model"] = MIXED
                    if raw != expected:
                        raise ValueError("changed_delivery")
                    row["generator_model"] = accepted[row["id"]]["generator_model"]
                row["input_fingerprint"] = input_fingerprint(row)
                if disposition == "classify":
                    blind_request(row)
                grouped[row["family_id"]].append(row)
            except (KeyError, TypeError, ValueError) as error:
                bad.append({**origin, "reason": str(error)})
    queues = {s: [] for s in ("classify", "clarify", "high_risk")}
    for family, group in grouped.items():
        head = group[0]
        keys = {duplicate_key(r) for r in group}
        if (len(group) != 3 or {r["id"] for r in group} != {f"{family}-{i}" for i in (1, 2, 3)}
                or len({(r["scenario"], r["disposition"], r["proposal"], None if r["id"] in accepted else r["generator_model"])
                        for r in group}) != 1 or len(keys) != 3 or keys & seen
                or scenario_hash(head) in seen_scenarios or family in prior_families):
            bad.append({"family_id": family, "reason": "inconsistent_incomplete_or_reused_family"})
            continue
        seen.update(keys)
        seen_scenarios.add(scenario_hash(head))
        queues[head["disposition"]].extend(group)
    output.mkdir(parents=True, exist_ok=False)
    for name, group in queues.items():
        write_jsonl(output / f"{name}.jsonl", group)
    write_jsonl(output / "quarantine.jsonl", bad)
    write_jsonl(output / "exclusions.jsonl", [_previous(r) for group in queues.values() for r in group])
    report = {"partition": partition, "quarantine_events": len(bad),
              "by_disposition": {k: len(v) for k, v in queues.items()},
              "by_proposal": dict(Counter(r["proposal"] for r in queues["classify"]))}
    write_json(output / "quality.json", report)
    if queues["classify"]:
        write_packets(sorted(queues["classify"], key=_rank), output / "packet", scope=partition)
    return report
