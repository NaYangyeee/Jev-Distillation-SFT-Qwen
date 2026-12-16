"""Offline Dev-v2 design and candidate checks. Never generate, label, split or publish data."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from scripts.audit_data_quality import ADMIN_TERMS, SYMPTOM_TERMS, cosine_matrix

from . import p3_intake as intake
from .contract import LABELS, POLICY, POLICY_VERSION, input_fingerprint
from .p3_consensus import evidence_sha256, verify_accepted
from .p3_guard import (MODELS, ROOT, Reserved, check_dialogue, check_pins, digest, exclusions,
                       normalized_hash, strict_json, strict_rows, train_pool)
from .p3_intake import require
from .p3_packets import _generation_path, _previous
from .p3_providers import blind_request
from .training_runtime import sha256
from .validate import STAGES, check, compact, write_jsonl


SIGNED_MATRIX = ROOT / "reports/project03_20261215/dev_v2_scenario_matrix.json"
SIGNED_MATRIX_SHA256 = "a30f1a92cfb576b071e4be4656cc4c075a1fc5069f787fffff517aeaee17cc04"
MATRIX = SIGNED_MATRIX.with_name("dev_v2_scenario_matrix_r2.json")
MATRIX_SHA256 = "b97c539189d992761a8c11c1c597fecd54ccc74c4db6e89f08e34fc0137f842b"
PARTITION = "dev-v2"
SITUATION_FIELDS = ("subject", "request", "facts", "constraints", "variant_axis")
SHORT_MODES = ("short_admin", "short_word", "short_symptom")
MEDICAL = SYMPTOM_TERMS + ("诊断", "药", "剂量", "手术", "治疗", "检查", "化验", "医学", "指标", "血压", "影像", "病因")
PROMPT = """仅供规划。任务卡的五项情景约束有空缺时禁止生成，须先补齐设计并由 Nayang 授权。
只用所分配的一份任务卡和 policy.json，不读仓库其他材料。
独创新场景，禁止参考或改写任何真实病例、训练、开发、测试数据。不要输出身份信息、诊疗答案或教师判定。
每张卡 assignments 内每族规划 3 条自然中文输入，主体、当前诉求、关键事实和约束一致，仅沿 variant_axis 变化。
禁止更换症状、科室或引入其他处境的意图。每族需人工逐条核查情景一致性。
严格遵循 F1–F6，proposal 只是采样目标。遇到歧义或高风险请停下交回，不能改填 other，不能伪造模型身份。
尤其注意两处易错边界。行政短答必须明确服务于整理病史。中途改问行政后须明确回到补记录才归 preconsult，
若最新目标仍是行政服务则归 info，请退回冲突场景，不能按族名强贴标签。
只交 UTF-8 JSONL，每行字段见 fields。generation_batch、generator_model 取卡片值，family_id、scenario、
proposal 取 assignment，id 依次追加 -1、-2、-3，disposition 固定 classify。禁止添加其他元数据。
history 为仅含 role、content 的数组，角色 user/assistant 交替，非空须以 assistant 结尾，可从助手提问开始。
user_input 只写本轮，正文及历史禁止带标签名、ID 和生成提示。context 为空对象或只有 stage，取值见 stages。
tags 为不重复的英文小写下划线标记，有历史必须标 multi_turn，按内容标 context_switch、multi_intent、
negation、hard_negative。短答为有历史且末轮去标点和空白后至多 7 字，按适用模式添加 short_modes 中的键。
hard_negative 必须加至少一个 boundaries 中的键。不能用堆标签替代内容。每个来源 51 行，按下述目标协调。
"""


def plan():
    """Keep the signed generation-v1 deck and historical 100-singleton experiment unchanged."""
    check_pins()
    require(sha256(SIGNED_MATRIX) == SIGNED_MATRIX_SHA256, "signed Dev-v2 matrix changed")
    payload = MATRIX.read_bytes().decode("utf8")
    require(digest(payload) == MATRIX_SHA256, "Dev-v2 matrix changed")
    matrix = strict_json(payload)
    require(matrix["partition"] == PARTITION and matrix["policy_version"] == POLICY_VERSION
            and matrix["design_version"] == "dev-v2-r2" and matrix["status"] == "design_only_not_generated"
            and matrix["family_rule"]["near_duplicate_ceiling"] == intake.NEAR, "wrong matrix")
    targets = matrix["targets"]
    remaining = {label: [f for f in matrix["families"] if f["class"] == label] for label in LABELS}
    require({label: len(group) for label, group in remaining.items()} == targets["families_by_class"]
            and {label: len(group) * 3 for label, group in remaining.items()} == targets["by_class"]
            and len({f["family"] for f in matrix["families"]}) == targets["families"] == 34
            and targets["rows_per_family"] == 3 and targets["rows"] == sum(targets["by_class"].values()) == 102,
            "inconsistent Dev-v2 targets")
    cards = []
    missing = {}
    for task in matrix["task_cards"]:
        batch, side = task["generation_batch"], task["provider"]
        label = LABELS[int(batch[-2:]) - 33]
        assignments = []
        for n in range(1, task["families"] + 1):
            family = remaining[label].pop(0)
            fid = f"mvp-{batch}-{n:02}"
            # R2 describes these fields but its family entries only include coarse topics.
            situation = {key: family.get(key) for key in SITUATION_FIELDS}
            if absent := [key for key, value in situation.items() if not value]:
                missing[fid] = absent
            assignments.append({"family_id": fid, "scenario": family["family"], "proposal": label,
                                "topic": family["topic"], "covers": family["covers"], **situation})
        cards.append({**task, "generator_model": MODELS[side], "assignments": assignments})
    require(not any(remaining.values()), "unassigned Dev-v2 family")
    # R2 uses G2 twice. Keep both named gates rather than indexing by ID.
    gate_ids = Counter(gate["id"] for gate in matrix["gates"])
    return {"status": "plan_only", "partition": PARTITION, "policy_version": POLICY_VERSION,
            "design_version": matrix["design_version"], "matrix_sha256": MATRIX_SHA256,
            "signed_matrix_sha256": SIGNED_MATRIX_SHA256, "targets": targets, "cards": cards,
            "family_rule": matrix["family_rule"], "missing_family_fields": missing, "gates": matrix["gates"],
            "duplicate_gate_ids": sorted(key for key, count in gate_ids.items() if count > 1),
            "approval_required_from": matrix["approval_required_from"], "generation_authorized": False,
            "quota": matrix["feature_quota"], "fields": sorted(intake.RAW), "stages": sorted(STAGES),
            "short_modes": dict(zip(SHORT_MODES, matrix["feature_quota"]["short_reply_modes"], strict=True)),
            "boundaries": {f"boundary_{i}": text for i, text in enumerate(matrix["hard_negative_boundaries"], 1)},
            "history_targets": {"gpt": [21, 20, 10], "claude": [20, 21, 10]},
            "generated_rows": 0, "published": False}


def _plan_json(path, content):
    # These bytes enter the cross-platform replay manifest.
    path.write_bytes((json.dumps(content, ensure_ascii=False, indent=2) + "\n").encode("utf8"))


def write_plan(output):
    design = plan()
    output = Path(output).resolve()
    if output.is_relative_to(ROOT.parent):
        require(output.is_relative_to(ROOT / "runs/project-03"), "use a new runs/project-03 directory")
    output.mkdir(parents=True, exist_ok=False)
    _plan_json(output / "policy.json", {k: POLICY[k] for k in ("version", "labels", "rules")})
    for side in MODELS:
        cards = [card for card in design["cards"] if card["provider"] == side]
        write_jsonl(output / f"{side}.jsonl", cards)
        hints = {k: design[k] for k in ("fields", "stages", "short_modes", "boundaries", "family_rule")}
        hints["按无历史、1至2条历史、3至4条历史分配"] = design["history_targets"][side]
        hints["每家建议下限"] = ("短答13，三种模式均覆盖。目标切换、多意图、难负例各10，切换含预问诊和范围外，"
                             "难负例覆盖六边界。每类否定2。各 stage 下任一类别不超过60%。"
                             "范围外含医疗词6，行政含症状词4，选科无症状词3，行政无行政词3。")
        (output / f"{side}.txt").write_text(PROMPT + json.dumps(hints, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf8", newline="\n")
    manifest = {**design, "files": {p.name: sha256(p) for p in sorted(output.iterdir())}}
    _plan_json(output / "manifest.json", manifest)
    return manifest


def _check_rows(raw_by_side, design):
    require(set(raw_by_side) == set(MODELS), "need both providers")
    assignments = {a["family_id"]: (card, a) for card in design["cards"] for a in card["assignments"]}
    groups = defaultdict(list)
    for side, raw_rows in raw_by_side.items():
        for raw in raw_rows:
            require(set(raw) == intake.RAW, "expected exactly 11 raw fields")
            fid = raw["family_id"]
            require(isinstance(fid, str) and fid in assignments, "unknown Dev-v2 family")
            card, spec = assignments[fid]
            require(card["provider"] == side and card["generator_model"] == raw["generator_model"]
                    and raw["scenario"] == spec["scenario"], "wrong provider, model or scenario")
            source = side + "_synthetic"
            row, repairs = check({**raw, "source": source, "policy_version": POLICY_VERSION},
                                 card["generation_batch"], {"proposal": spec["proposal"], "disposition": "classify"},
                                 source=source)
            require(not repairs, "input requires repair")
            check_dialogue(row)
            blind_request(row)
            row.update(partition=PARTITION, proposed_label=row.pop("proposal"), input_fingerprint=input_fingerprint(row),
                       review_status="pending", risk_trigger=None, risk_review_status="not_assessed")
            groups[fid].append(row)
    require(groups.keys() == assignments.keys(), "missing Dev-v2 family")
    for group in groups.values():
        intake.validate_family(group)
    return sorted((r for group in groups.values() for r in group), key=lambda r: r["id"])


def _coverage(rows, design):
    quota, counts = design["quota"], Counter()
    history, stage, negations, switches = Counter(), defaultdict(Counter), Counter(), Counter()
    for row in rows:
        label, tags = row["proposed_label"], set(row["tags"])
        text, depth = compact(row["user_input"]), len(row["history"])
        require(depth <= 4, "history exceeds two rounds")
        history[(depth + 1) // 2] += 1
        stage[row["context"].get("stage", "absent")][label] += 1
        short = bool(depth and len(text) <= 7)
        require(not tags.intersection(SHORT_MODES) or short, "incorrect short reply tag")
        require("context_switch" not in tags or depth, "switch without history")
        require(("hard_negative" in tags) == bool(tags.intersection(design["boundaries"])),
                "unbound hard negative")
        counts.update(tags.intersection((*SHORT_MODES, *design["boundaries"], "multi_intent", "hard_negative")))
        counts["short_reply"] += int(short)
        switches[label] += int("context_switch" in tags)
        negations[label] += int("negation" in tags)
        symptom = any(term in text for term in SYMPTOM_TERMS)
        counts["other_with_medical_vocabulary"] += int(label == "other" and any(t in text for t in MEDICAL))
        counts["info_with_symptom_vocabulary"] += int(label == "info" and symptom)
        counts["triage_without_symptom_vocabulary"] += int(label == "triage" and not symptom)
        counts["info_without_administrative_vocabulary"] += int(label == "info" and not any(t in text for t in ADMIN_TERMS))
    counts["context_switch"] = sum(switches.values())
    expected = [sum(x) for x in zip(*design["history_targets"].values(), strict=True)]
    require([history[n] for n in range(3)] == expected, "history quota")
    require(all(max(c.values()) <= quota["max_stage_class_purity"] * sum(c.values()) for c in stage.values()),
            "stage shortcut")
    require(all(negations[label] >= quota["negation_min_per_class"] for label in LABELS), "negation quota")
    require(switches["preconsult"] and switches["other"], "missing switch coverage")
    for key in (*SHORT_MODES, *design["boundaries"]):
        require(counts[key], f"missing {key}")
    for key, target in quota.items():
        if key.endswith("_min"):
            require(counts[key[:-4]] >= target, f"unmet quota: {key}")
    return {"by_proposal": Counter(r["proposed_label"] for r in rows), "history": history,
            "features": counts, "stage_by_proposal": stage, "negation_by_proposal": negations,
            "switch_by_proposal": switches, "author_tags_require_review": True}


def _isolate(rows):
    """Check every delivery, including withheld groups, challenges and superseded inputs."""
    pool = train_pool()
    protected = exclusions()
    for read in (intake.supplemented_deliveries, intake.current_deliveries):
        delivered, _, challenges, _ = read()
        pool.extend(delivered + challenges)
    reserved = Reserved(protected + [_previous(r) for r in pool])
    for row in rows:
        reserved.reject(row)
    # A revision may retain an ID but change its text. Keep both for similarity checks.
    unique = {normalized_hash(r): r for r in pool}
    refs = [dict(r, id="reference-" + key) for key, r in unique.items()]
    require(not intake.duplicates(rows, refs), "duplicate or near duplicate (Dice)")
    hits = cosine_matrix([r["user_input"] for r in rows], [r["user_input"] for r in refs], intake.NEAR)
    require(not hits, "training near duplicate (TF-IDF)")
    return {"training_inputs": len(refs), "reserved": Counter(r["split"] for r in protected),
            "training_near_hits": 0, "reserved_exact_hits": 0, "semantic_uniqueness_proven": False}


def _final_labels(rows, accepted):
    """Optional independent evidence check. Never force final labels to match proposals."""
    index = intake.by_id(accepted)
    require(index.keys() == {r["id"] for r in rows}, "incomplete Dev-v2 evidence")
    counts = Counter()
    for row in rows:
        evidence = index[row["id"]]
        require(all(evidence.get(key) == value and key in evidence for key, value in row.items()),
                "candidate changed during review")
        verify_accepted(evidence)
        if evidence["status"] == "human_adjudicated":
            require(evidence.get("evidence_sha256") == evidence_sha256(evidence), "unbound adjudication")
        counts[evidence["final_label"]] += 1
    require(set(counts) == set(LABELS), "missing final class")
    return counts


def validate(raw_by_side, *, accepted=None):
    design = plan()
    rows = _check_rows(raw_by_side, design)
    report = {"partition": PARTITION, "matrix_sha256": MATRIX_SHA256, "policy_version": POLICY_VERSION,
              "rows": len(rows), "families": len({r["family_id"] for r in rows}),
              "candidate_sha256": digest(json.dumps(rows, ensure_ascii=False, sort_keys=True)),
              "isolation": _isolate(rows), "coverage": _coverage(rows, design),
              "family_situation_review": "manual_review_required",
              "by_final_label": None if accepted is None else _final_labels(rows, accepted),
              "reserved_near_hits": None, "published": False, "trainable": 0}
    return report, rows


def _custodian_hits(rows):
    """Separate owner-side scan only, never called by plan, validate, generation or review."""
    from .p3_audit import indexed
    from .p3_guard import E1

    check_pins()
    protected = exclusions()
    hits = set()
    for split, path in (("dev", E1 / "dev.jsonl"), ("eval", ROOT / "eval/eval.jsonl")):
        manifest = strict_json(path.with_name("manifest.json").read_text(encoding="utf8"))
        known = {r["id"]: r["input_fingerprint"] for r in protected if r["split"] == split}
        records = indexed(path, len(known), manifest["outputs"][path.name]["sha256"])
        require(records.keys() == known.keys(), "reserved inventory mismatch")
        texts = []
        for uid, row in records.items():
            payload = strict_json(row["messages"][1]["content"])
            require(input_fingerprint({**payload, "policy_version": POLICY_VERSION}) == known[uid],
                    "reserved fingerprint mismatch")
            texts.append(payload["user_input"])
        for hit in cosine_matrix([r["user_input"] for r in rows], texts, intake.NEAR):
            hits.add(rows[hit["index"]]["input_fingerprint"])
    return sorted(hits)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("plan").add_argument("--output", type=Path, required=True)
    for name in ("validate", "custodian-check"):
        sub = subs.add_parser(name)
        for side in MODELS:
            sub.add_argument("--" + side, type=Path, required=True)
        if name == "custodian-check":
            sub.add_argument("--authorize-reserved-scan", action="store_true", required=True,
                             help="Separate data custodian only. Never run in a generation/review session.")
        else:
            sub.add_argument("--accepted", type=Path)
    args = parser.parse_args(argv)
    if args.command == "plan":
        result = write_plan(args.output)
        summary = {k: result[k] for k in ("status", "design_version", "targets", "duplicate_gate_ids",
                                         "generation_authorized", "generated_rows", "published")}
        print(json.dumps({**summary, "families_missing_fields": len(result["missing_family_fields"])}))
        return

    def inbox(path):
        return strict_rows(_generation_path(path, PARTITION))

    accepted = inbox(args.accepted) if getattr(args, "accepted", None) else None
    report, rows = validate({side: inbox(getattr(args, side)) for side in MODELS}, accepted=accepted)
    if args.command == "custodian-check":
        try:
            hits = _custodian_hits(rows)
        except Exception:
            raise SystemExit("reserved scan failed, do not use this batch") from None
        print(json.dumps({"candidate_sha256": report["candidate_sha256"], "reserved": report["isolation"]["reserved"],
                          "threshold": intake.NEAR, "rejected_candidate_fingerprints": hits}))
        if hits:
            raise SystemExit("reserved similarity hit, reject affected families without rewriting")
    else:
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
