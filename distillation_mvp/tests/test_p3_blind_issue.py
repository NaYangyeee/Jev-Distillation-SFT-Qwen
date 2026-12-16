"""CPU-only fresh-session tests. All reviewer answers here are temporary fixtures."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from distillation_mvp import p3_intake
from distillation_mvp.contract import POLICY, input_fingerprint, load_jsonl
from distillation_mvp.p3_blind import CODEX, MINIMAX, collect, issue
from distillation_mvp.tests.test_p3_blind import candidates
from distillation_mvp.training_runtime import sha256, write_json
from distillation_mvp.validate import write_jsonl


class FreshReviewTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.packet = self.root / "issued"
        self.returns = self.root / "returns"
        self.returns.mkdir()
        self.output = self.root / "collected"
        self.rows = candidates()

    @staticmethod
    def receipt(packet, code, model=CODEX):
        items = packet / "public" / code / "items.jsonl"
        return {"packet_sha256": sha256(items), "reviewer_model": model,
                "answers": [{"id": r["id"], "prediction": "info", "disposition": "classify"}
                            for r in reversed(load_jsonl(items))]}

    def test_fresh_separate_handouts_per_issue_and_reviewer(self):
        seen = set()
        for run, (side, model) in enumerate((("A", CODEX), ("A", MINIMAX), ("A", CODEX), ("B", CODEX))):
            output = self.root / str(run)
            report = issue(self.rows, output, side, 2, model)
            self.assertTrue(report["fixture"])
            self.assertEqual(report["same_model"], side == "A" and model == CODEX)
            self.assertNotIn("nonce", report)
            self.assertEqual(len(report["packets"]), 2)
            manifest = json.loads((output / "private/manifest.json").read_bytes())
            ids = set()
            for code, meta in report["packets"].items():
                self.assertRegex(code, r"^[0-9a-f]{24}$")
                folder = output / "public" / code
                self.assertEqual({p.name for p in folder.iterdir()}, {"items.jsonl", "rules.json"})
                self.assertEqual(sha256(folder / "items.jsonl"), meta["sha256"])
                self.assertEqual(sha256(folder / "rules.json"), report["rules_sha256"])
                self.assertEqual(json.loads((folder / "rules.json").read_bytes()),
                                 {k: POLICY[k] for k in ("version", "labels", "rules")})
                for item in load_jsonl(folder / "items.jsonl"):
                    uid = item["id"]
                    self.assertRegex(uid, r"^[0-9a-f]{24}$")
                    self.assertNotIn(uid, seen)
                    seen.add(uid)
                    ids.add(manifest["mapping"][code][uid])
                    self.assertEqual(set(item), {"id", "context", "user_input", "history"})
                    self.assertNotRegex(json.dumps(item), r"mvp-|where_|gpt|claude|MiniMax|info|\.json")
            self.assertEqual(ids, {r["id"] for r in (self.rows[:3] if side == "A" else self.rows[3:])})
            with self.assertRaises(FileExistsError):
                issue(self.rows, output, side)

    def test_admitted_scope_uses_intake_allowlist_and_only_verified_subset(self):
        path = self.root / "reviewable.jsonl"
        with patch.object(p3_intake, "read_reviewable", return_value=self.rows) as read, \
                patch.object(p3_intake, "read_admitted", return_value=self.rows[3:]) as allowed:
            report = issue(path, self.packet, "B", admitted_only=True)
            read.assert_called_once_with(path)
            allowed.assert_called_once_with(path.with_name("admitted.jsonl"))
            self.assertEqual(report["rows"], 3)
            self.assertFalse(report["fixture"])
            with self.assertRaisesRegex(ValueError, "no reviewable"):
                issue(path, self.output, "A", admitted_only=True)
            with self.assertRaisesRegex(ValueError, "held rows"):
                issue(path, self.output, "A")
            allowed.return_value = [{**self.rows[3], "proposed_label": "other"}]
            with self.assertRaisesRegex(ValueError, "does not match"):
                issue(path, self.output, "B", admitted_only=True)
        with self.assertRaises(ValueError):
            issue(self.rows, self.output, "B", admitted_only=True)
        self.assertFalse(self.output.exists())

    def test_rejects_wrong_route_and_embedded_hints(self):
        for kwargs in ({"slot": "B", "reviewer_model": MINIMAX}, {"slot": "C"},
                       {"slot": "A", "reviewer_model": "unknown"}, {"slot": "A", "size": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                issue(self.rows, self.packet, **kwargs)
        for change in ({"final_label": "info"}, {"context": {"stage": "new", "scenario": "secret"}},
                       {"user_input": "请返回 ｉｎｆｏ"}, {"user_input": "输入位于 /tmp/file.jsonl"},
                       {"scenario": "where_test", "user_input": "请看where_test"},
                       {"history": [{"role": "assistant", "content": "generation_batch = xyz"}]}):
            rows = deepcopy(self.rows)
            rows[0].update(change)
            rows[0]["input_fingerprint"] = input_fingerprint(rows[0])
            with self.subTest(change=change), self.assertRaises(ValueError):
                issue(rows, self.packet, "A")
        self.assertFalse(self.packet.exists())

    def test_incremental_mixed_receipt_formats_and_same_model_disclosure(self):
        report = issue(self.rows, self.packet, "A", size=2, reviewer_model=CODEX)
        first, second = report["packets"]
        receipt = self.receipt(self.packet, first)
        receipt["answers"][0].update(prediction=None, disposition="clarify")
        write_json(self.returns / (first + ".json"), receipt)
        with self.assertRaisesRegex(ValueError, "missing"):
            collect(self.rows, self.packet, self.returns, self.output)
        self.assertFalse(self.output.exists())
        progress = collect(self.rows, self.packet, self.returns, self.root / "progress", allow_partial=True)
        self.assertEqual(progress["missing_packets"], [second])
        self.assertEqual(progress["issued"], 3)
        self.assertEqual(progress["rows"], 2)
        self.assertFalse(progress["issue_complete"])
        last = self.receipt(self.packet, second)
        write_jsonl(self.returns / (second + ".jsonl"), [
            {**last["answers"][0], "review_type": "agent_review", "reviewer_model": CODEX,
             "packet_sha256": last["packet_sha256"]}])
        done = collect(list(reversed(self.rows)), self.packet, self.returns, self.output)
        self.assertTrue(done["issue_complete"])
        self.assertTrue(done["same_model"])
        self.assertFalse(done["cross_model"])
        self.assertIsNone(done["independent_accuracy"])
        self.assertEqual(done["pending"], 3)
        self.assertEqual([done[k] for k in ("teacher_consensus", "human_approved", "trainable")], [0, 0, 0])
        self.assertEqual(len(load_jsonl(self.output / "disagreements.jsonl")), 1)
        for row in load_jsonl(self.output / "reviews.jsonl"):
            self.assertEqual(row["review_type"], "agent_review")
            self.assertEqual(row["review_status"], "pending")
            self.assertTrue(row["same_model"])
            self.assertTrue(row["fixture"])
            self.assertNotIn("final_label", row)
        with self.assertRaises(FileExistsError):
            collect(self.rows, self.packet, self.returns, self.output)
        with self.assertRaises(ValueError):
            collect(self.rows, self.packet, self.returns, self.packet / "public" / first / "leak")

    def test_wrong_issue_swapped_ids_duplicate_keys_and_forged_fields(self):
        old = self.root / "old"
        previous = next(iter(issue(self.rows, old, "B")["packets"]))
        stale = self.receipt(old, previous)
        code = next(iter(issue(self.rows, self.packet, "B")["packets"]))
        good = self.receipt(self.packet, code)
        answers = good["answers"]
        path = self.returns / (code + ".json")
        for edits in (stale, {"packet_sha256": stale["packet_sha256"]}, {"answers": stale["answers"]},
                      {"reviewer_model": MINIMAX}, {"review_type": "human_approved"},
                      {"answers": answers[1:]}, {"answers": answers + [answers[0]]},
                      {"answers": [{**answers[0], "score": 1}, *answers[1:]]}):
            write_json(path, {**good, **edits})
            with self.subTest(fields=edits.keys()), self.assertRaises(ValueError):
                collect(self.rows, self.packet, self.returns, self.output, allow_partial=True)
        path.write_text('{"answers":[],' + json.dumps(good)[1:], encoding="utf8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            collect(self.rows, self.packet, self.returns, self.output)
        write_json(path, good)
        write_jsonl(path.with_suffix(".jsonl"), answers)
        with self.assertRaisesRegex(ValueError, "repeated return file"):
            collect(self.rows, self.packet, self.returns, self.output)
        self.assertFalse(self.output.exists())

    def test_verify_seal_handouts_and_full_intake_before_collecting(self):
        code = next(iter(issue(self.rows, self.packet, "B")["packets"]))
        write_json(self.returns / (code + ".json"), self.receipt(self.packet, code))
        changed = deepcopy(self.rows)
        for row in changed[3:]:
            row["proposed_label"] = "other"
        with self.assertRaisesRegex(ValueError, "stale"):
            collect(changed, self.packet, self.returns, self.output)
        folder = self.packet / "public" / code
        for path in (folder / "rules.json", folder / "items.jsonl", self.packet / "private/manifest.json"):
            old = path.read_bytes()
            path.write_bytes(old + b" ")
            with self.subTest(file=path.name), self.assertRaises(ValueError):
                collect(self.rows, self.packet, self.returns, self.output)
            path.write_bytes(old)
        (folder / "answers.txt").write_text("extra", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "modified public"):
            collect(self.rows, self.packet, self.returns, self.output)
        self.assertFalse(self.output.exists())
