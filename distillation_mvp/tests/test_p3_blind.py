"""CPU-only tests. All review responses are temporary fixtures."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from distillation_mvp.contract import POLICY_VERSION, input_fingerprint, load_jsonl
from distillation_mvp.p3_blind import CODEX, MINIMAX, merge, prepare, validate
from distillation_mvp.training_runtime import sha256
from distillation_mvp.validate import write_jsonl


def candidates():
    rows = []
    for side, model, text in (("gpt", CODEX, "停车场"), ("claude", MINIMAX, "收费处")):
        batch = f"p3{side}01"
        family = f"mvp-{batch}-01"
        for i in range(1, 4):
            row = {
                "id": f"{family}-{i}", "family_id": family, "generation_batch": batch,
                "source": f"{side}_synthetic", "generator_model": model,
                "scenario": "where_" + side, "policy_version": POLICY_VERSION,
                "history": [{"role": "user", "content": "能问一下吗？"},
                            {"role": "assistant", "content": "想去哪里？"}],
                "user_input": f"{i}号{text}在哪里", "context": {"stage": "registered"},
                "tags": ["multi_turn"], "disposition": "classify",
                "review_status": "pending", "proposed_label": "info",
                "risk_trigger": None, "risk_review_status": "not_assessed", "partition": "train-v1",
            }
            row["input_fingerprint"] = input_fingerprint(row)
            rows.append(row)
    return rows


class BlindReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.packet, self.output = root / "packet", root / "merged"
        self.rows = candidates()
        self.manifest = prepare(self.rows, self.packet)
        self.a, self.b = root / "a.jsonl", root / "b.jsonl"
        for slot, result in (("A", self.a), ("B", self.b)):
            meta = self.manifest["packets"][slot]
            write_jsonl(result, [
                {"id": row["id"], "review_type": "agent_review", "reviewer_model": meta["reviewer_model"],
                 "packet_sha256": meta["sha256"], "prediction": "info", "disposition": "classify"}
                for row in reversed(load_jsonl(self.packet / f"{slot}.jsonl"))
            ])

    def test_only_anonymous_inputs_routed_by_actual_model(self):
        other = self.packet.with_name("other")
        self.assertEqual(prepare(list(reversed(self.rows)), other), self.manifest)
        for slot, model in (("A", MINIMAX), ("B", CODEX)):
            path = self.packet / f"{slot}.jsonl"
            meta = self.manifest["packets"][slot]
            self.assertEqual(meta["reviewer_model"], model)
            self.assertNotEqual(meta["generator_model"], model)
            self.assertEqual(sha256(path), meta["sha256"])
            self.assertEqual(path.read_bytes(), (other / path.name).read_bytes())
            self.assertNotRegex(path.read_text(encoding="utf-8"), r"gpt|codex|MiniMax|claude|info|mvp-")
            for row in load_jsonl(path):
                self.assertEqual(set(row), {"id", "user_input", "history", "context"})
                self.assertRegex(row["id"], r"^b-[0-9a-f]{20}$")
        with self.assertRaises(FileExistsError):
            prepare(self.rows, self.packet)

    def test_no_bypass_for_unsafe_or_unblinded_rows(self):
        for changes in (
            {"review_status": "human_approved"}, {"review_status": "teacher_pseudo"},
            {"generator_model": MINIMAX}, {"partition": "dev-v1"},
            {"risk_trigger": True}, {"tags": ["risk_challenge"]},
            {"disposition": "clarify"}, {"disposition": "high_risk"},
            {"user_input": "由Codex编写"}, {"user_input": "按 info 回答"},
            {"context": {"proposed_label": "other"}},
            {"history": [{"role": "assistant", "content": "你好", "source": "abc"}]},
            {"input_fingerprint": "bad"}, {"policy_version": "old"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                rows = deepcopy(self.rows)
                rows[0].update(changes)
                if "input_fingerprint" not in changes:
                    rows[0]["input_fingerprint"] = input_fingerprint(rows[0])
                prepare(rows, self.output)
        for invalid in (self.rows[1:], self.rows * 2, self.rows[:3]):
            with self.assertRaises(ValueError):
                prepare(invalid, self.output)

    def test_merge_preserves_pending_and_queues_abstentions(self):
        results = load_jsonl(self.b)
        results[0].update(prediction="other")
        results[1].update(prediction=None, disposition="clarify")
        results[2].update(prediction=None, disposition="high_risk")
        write_jsonl(self.b, results)
        single = validate(self.rows, self.packet, "B", self.b)
        self.assertEqual(single["disagreements"], 3)
        summary = merge(self.rows, self.packet, self.a, self.b, self.output)
        self.assertEqual(summary["proposal_agreement"], 0.5)
        self.assertIsNone(summary["independent_accuracy"])
        self.assertEqual(summary["pending"], 6)
        self.assertEqual(summary["human_approved"], 0)
        self.assertEqual(summary["teacher_pseudo"], 0)
        self.assertEqual(len(load_jsonl(self.output / "disagreements.jsonl")), 3)
        for review in load_jsonl(self.output / "reviews.jsonl"):
            self.assertEqual(review["review_status"], "pending")
            self.assertEqual(review["review_type"], "agent_review")
            self.assertNotIn("final_label", review)
            self.assertNotIn("prediction", review)
            self.assertNotEqual(review["reviewer_model"], review["generator_model"])
        with self.assertRaises(FileExistsError):
            merge(self.rows, self.packet, self.a, self.b, self.output)

    def test_rejects_incomplete_foreign_stale_and_forged_returns(self):
        results = load_jsonl(self.a)
        for changes in (
            {"id": "foreign"}, {"review_type": "human_approved"}, {"reviewer_model": CODEX},
            {"reviewer_model": "Claude"}, {"packet_sha256": "stale"}, {"final_label": "info"},
            {"disposition": "clarify"}, {"prediction": None}, {"prediction": "unknown"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                write_jsonl(self.a, [{**results[0], **changes}, *results[1:]])
                merge(self.rows, self.packet, self.a, self.b, self.output)
        for invalid in (results[:2], [*results, results[0]], load_jsonl(self.b)):
            write_jsonl(self.a, invalid)
            with self.assertRaises(ValueError):
                merge(self.rows, self.packet, self.a, self.b, self.output)
        self.a.write_text("\n".join('{"prediction":"other",' + json.dumps(r)[1:]
                                    for r in results), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            merge(self.rows, self.packet, self.a, self.b, self.output)
        self.assertFalse(self.output.exists())

    def test_modified_manifest_packet_and_private_proposal_cannot_be_reused(self):
        rows = deepcopy(self.rows)
        for row in rows[:3]:
            row["proposed_label"] = "other"
        with self.assertRaises(ValueError):
            merge(rows, self.packet, self.a, self.b, self.output)
        for name in ("A.jsonl", "B.jsonl", "manifest.json"):
            path = self.packet / name
            old = path.read_bytes()
            path.write_bytes(old + b" ")
            with self.assertRaises(ValueError):
                merge(self.rows, self.packet, self.a, self.b, self.output)
            path.write_bytes(old)
        self.assertFalse(self.output.exists())
