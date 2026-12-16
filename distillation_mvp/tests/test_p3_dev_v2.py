"""Synthetic, non-linguistic Dev-v2 checks. No real developer or evaluation examples."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from distillation_mvp import p3_dev_v2 as dev, p3_guard as guard
from distillation_mvp.contract import render_user
from distillation_mvp.tests.test_p3_jev import accepted_examples


def fixture():
    # Private-use Unicode markers exercise lexical and overlap checks without authoring real dialogues.
    design = dev.plan()
    chunks = {side: [] for side in dev.MODELS}
    for card in design["cards"]:
        side = card["provider"]
        single, one, _ = design["history_targets"][side]
        for assignment in card["assignments"]:
            for v in (1, 2, 3):
                i = len(chunks[side])
                marker = chr(0xE000 + i + (100 if side == "gpt" else 0))
                label = assignment["proposal"]
                text = marker + {"other": "药", "info": "疼"}.get(label, "") + marker
                depth = 0 if i < single else 2 if i < single + one else 4
                history = [{"role": role, "content": marker} for role in ["user", "assistant"] * (depth // 2)]
                tags = ["negation", "hard_negative", "multi_intent", "boundary_" + str(1 + i % 6)]
                if depth:
                    tags.extend(["multi_turn", "context_switch", dev.SHORT_MODES[i % 3]])
                fid = assignment["family_id"]
                chunks[side].append({
                    "id": f"{fid}-{v}", "family_id": fid, "generation_batch": card["generation_batch"],
                    "generator_model": card["generator_model"], "user_input": text, "history": history,
                    "scenario": assignment["scenario"], "proposal": label, "disposition": "classify",
                    "tags": tags, "context": {},
                })
    return chunks


class DevV2Test(unittest.TestCase):
    def test_design_is_separate_complete_and_not_a_candidate_deck(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "plan"
            plan = dev.write_plan(output)
            self.assertEqual(plan["status"], "plan_only")
            self.assertEqual(plan["design_version"], "dev-v2-r2")
            self.assertEqual(plan["matrix_sha256"], dev.sha256(dev.MATRIX))
            self.assertEqual(plan["signed_matrix_sha256"], dev.sha256(dev.SIGNED_MATRIX))
            self.assertFalse(plan["generation_authorized"])
            self.assertEqual(plan["approval_required_from"], "Nayang")
            self.assertEqual(plan["generated_rows"], 0)
            self.assertFalse(plan["published"])
            self.assertEqual(len(plan["cards"]), 8)
            self.assertEqual(plan["targets"]["by_class"], {"triage": 27, "preconsult": 27, "info": 24, "other": 24})
            self.assertEqual((plan["targets"]["rows"], plan["targets"]["rows_per_family"]), (102, 3))
            self.assertEqual(plan["duplicate_gate_ids"], ["G2"])
            self.assertCountEqual([g["name"] for g in plan["gates"] if g["id"] == "G2"],
                                  ["family_situation", "frozen_eval_overlap"])
            assignments = []
            for side in dev.MODELS:
                cards = guard.strict_rows(output / f"{side}.jsonl")
                self.assertEqual(sum(len(c["assignments"]) for c in cards), 17)
                assignments.extend(a for c in cards for a in c["assignments"])
                self.assertTrue(all(c["partition"] == "dev-v2" and c["provider"] == side for c in cards))
                instructions = (output / f"{side}.txt").read_text(encoding="utf8")
                self.assertIn(plan["family_rule"]["one_situation_per_family"], instructions)
            self.assertEqual(len({a["family_id"] for a in assignments}), 34)
            self.assertEqual(len({a["scenario"] for a in assignments}), 34)
            self.assertEqual(Counter(a["proposal"] for a in assignments), plan["targets"]["families_by_class"])
            fields = ["subject", "request", "facts", "constraints", "variant_axis"]
            self.assertEqual(plan["missing_family_fields"], {a["family_id"]: fields for a in assignments})
            self.assertTrue(all(a[field] is None for a in assignments for field in fields))
            self.assertFalse(any("user_input" in a or "final_label" in a for a in assignments))
            with self.assertRaises(FileExistsError):
                dev.write_plan(output)

    def test_matrix_pins_and_partition_protection(self):
        for pin in ("MATRIX_SHA256", "SIGNED_MATRIX_SHA256"):
            with self.subTest(pin=pin), patch.object(dev, pin, "0" * 64), self.assertRaisesRegex(ValueError, "matrix"):
                dev.plan()
        for path in (dev.ROOT / "data", dev.ROOT / "eval", dev.ROOT / "tasks/generation-v1"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "runs/project-03"):
                dev.write_plan(path)

    def test_candidate_only_checks_cannot_read_reserved_or_mixed_text(self):
        forbidden = {dev.ROOT / "candidates/validated.jsonl", dev.ROOT / "eval/eval.jsonl",
                     guard.E1 / "dev.jsonl", guard.E1 / "teacher_eval_reference.jsonl", dev.ROOT.parent / ".env"}
        original = Path.open

        def monitor(path, *args, **kwargs):
            self.assertNotIn(path.resolve(), forbidden)
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", monitor):
            report, rows = dev.validate(fixture())
            for path in forbidden:
                with self.assertRaisesRegex(ValueError, "allowlist"):
                    dev.main(["validate", "--gpt", str(path), "--claude", str(path)])
        self.assertEqual(report["coverage"]["by_proposal"], dev.plan()["targets"]["by_class"])
        self.assertEqual((report["rows"], report["families"], report["trainable"]), (102, 34, 0))
        self.assertEqual(report["isolation"]["reserved"], {"dev": 9, "eval": 192})
        # E1, supplemented deliveries, challenges, and distinct normalized revisions.
        self.assertEqual(report["isolation"]["training_inputs"], 999 + 216 + 6 + 76)
        self.assertIsNone(report["by_final_label"])
        self.assertIsNone(report["reserved_near_hits"])
        self.assertEqual(report["family_situation_review"], "manual_review_required")
        self.assertTrue(all(r["review_status"] == "pending" and "final_label" not in r for r in rows))

    def test_incomplete_triples_identity_challenges_and_leaks(self):
        design = dev.plan()
        raw = fixture()
        for change in ({"proposal": "info"}, {"id": raw["gpt"][1]["id"]}, {"scenario": "case_1"},
                       {"generation_batch": "p3gpt00"}, {"generator_model": "unknown"}, {"partition": "dev-v2"},
                       {"disposition": "clarify"}, {"tags": ["high_risk"]}, {"history": [{"role": "user", "content": "x"}]},
                       {"context": {"active_task": "info"}}, {"final_label": "other"}, {"user_input": "info"}):
            chunk = deepcopy(raw)
            chunk["gpt"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                dev._check_rows(chunk, design)
        for n in (1, 2, 3):
            with self.assertRaisesRegex(ValueError, "family"):
                dev._check_rows({**raw, "gpt": raw["gpt"][n:]}, design)

    def test_exact_and_near_duplicates_include_superseded_quarantined_and_challenge_inputs(self):
        row, other = dev._check_rows(fixture(), dev.plan())[:2]
        frozen = dev._previous(dict(row, id="old", family_id="reserved", scenario="reserved"))
        old = dict(row, id="x", family_id="renamed", scenario="old")
        new = dict(old, user_input="新")
        empty = ([], set(), [], {})
        for legacy, current, excluded in (
                (empty, empty, [frozen]),
                (([old], {"x"}, [], {}), ([new], set(), [], {}), []),
                (empty, ([old], set(), [], {}), []),
                (empty, ([], set(), [old], {}), [])):
            with (patch.object(dev, "train_pool", return_value=[]),
                  patch.object(dev, "exclusions", return_value=excluded),
                  patch.object(dev.intake, "supplemented_deliveries", return_value=legacy),
                  patch.object(dev.intake, "current_deliveries", return_value=current),
                  self.assertRaisesRegex(ValueError, "duplicate reserved")):
                dev._isolate([dict(row, user_input=row["user_input"] + "。")])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            dev._isolate([row, dict(other, user_input=row["user_input"])])
        with self.assertRaisesRegex(ValueError, "Dice"):
            dev._isolate([dict(row, user_input="abcdefghijk"), dict(other, user_input="abcdefghijk9")])

    def test_near_duplicates_check_both_texts_even_if_id_is_reused(self):
        row = dev._check_rows(fixture(), dev.plan())[0]
        base = dict(row, id="same-id", family_id="prior", scenario="prior")
        old = dict(base, user_input="abcdefghijk")
        new = dict(base, user_input="lmnopqrstuv")
        with (patch.object(dev, "train_pool", side_effect=list),
              patch.object(dev, "exclusions", return_value=[]),
              patch.object(dev.intake, "supplemented_deliveries", return_value=([old], set(), [], {})),
              patch.object(dev.intake, "current_deliveries", return_value=([new], set(), [], {}))):
            self.assertEqual(dev._isolate([row])["training_inputs"], 2)
            for ref in (old, new):
                with self.subTest(text=ref["user_input"]), self.assertRaisesRegex(ValueError, "Dice"):
                    dev._isolate([dict(row, user_input=ref["user_input"] + "9")])

    def test_shortcut_and_feature_checks_use_text_and_history(self):
        design = dev.plan()
        rows = dev._check_rows(fixture(), design)
        for field, value, pattern in (("context", {"stage": "new"}, "shortcut"),
                                      ("tags", ["short_admin"], "short reply")):
            with self.assertRaisesRegex(ValueError, pattern):
                dev._coverage([{**rows[0], field: value}, *rows[1:]], design)
        with self.assertRaisesRegex(ValueError, "symptom"):
            dev._coverage([{**r, "user_input": "x"} if r["proposed_label"] == "info" else r for r in rows], design)
        with self.assertRaisesRegex(ValueError, "negation"):
            dev._coverage([{**r, "tags": set(r["tags"]) - {"negation"}} for r in rows], design)

    def test_acceptance_cannot_be_inferred_from_proposals_or_weak_evidence(self):
        rows = dev._check_rows(fixture(), dev.plan())
        accepted, _ = accepted_examples(rows)
        with self.assertRaisesRegex(ValueError, "final class"):
            dev._final_labels(rows, accepted)
        for i, item in enumerate(accepted):
            label = dev.LABELS[i % 4]
            item["final_label"] = label
            for provider, proof in item["teachers"].items():
                proof["prediction"] = label
                if provider == "jev":
                    proof["raw_response"]["data"]["answers"]["intent"]["choice"] = label
                else:
                    proof["raw_response"] = label
        self.assertEqual(sum(dev._final_labels(rows, accepted).values()), 102)
        for change in ({"teachers": {}}, {"user_input": "x"}, {"status": "agent_review"}):
            with self.assertRaises(ValueError):
                dev._final_labels(rows, [{**accepted[0], **change}, *accepted[1:]])

    def test_custodian_only_with_disposable_fake_manifests(self):
        row, other = dev._check_rows(fixture(), dev.plan())[:2]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            denied = []
            for folder, split, sample in ((root / "eval", "eval", row), (root / "E1", "dev", other)):
                path = folder / f"{split}.jsonl"
                dev.write_jsonl(path, [{"id": sample["id"], "messages": [{}, {"content": render_user(sample)}]}])
                dev._plan_json(folder / "manifest.json", {"outputs": {path.name: {"sha256": dev.sha256(path)}}})
                denied.append({**dev._previous(sample), "split": split})
            with (patch.object(dev, "ROOT", root), patch.object(guard, "E1", root / "E1"),
                  patch.object(dev, "exclusions", return_value=denied)):
                self.assertEqual(dev._custodian_hits([row]), [row["input_fingerprint"]])
                denied[0]["input_fingerprint"] = "tampered"
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    dev._custodian_hits([row])
