"""Contract, isolation and immutable receipts for the checked-in tranche."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from distillation_mvp import p3_guard as guard, p3_intake as intake, p3_packets as packets
from distillation_mvp.p3_blind import prepare as blind
from distillation_mvp.validate import write_jsonl


class IntakeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.snapshot = Path(cls.temp.name) / "snapshot"
        cls.stats = intake.prepare(cls.snapshot)
        cls.data = guard.strict_rows(cls.snapshot / "reviewable.jsonl")
        cls.card = {t["generation_batch"]: t for t in packets.generation_tasks()}
        cls.sample = guard.strict_rows(guard.TASKS / "output/gpt/review_queue.jsonl")[0]

    def test_no_double_count_or_challenge_promotion(self):
        self.assertEqual(self.stats["classification_pending"], 208)
        self.assertEqual(self.stats["complete_by_id"], 204)
        self.assertEqual(self.stats["challenges_excluded"], {"clarify": 3, "high_risk": 3})
        self.assertEqual(len(self.data), 198)
        self.assertEqual(len(self.stats["history_or_context_errors"]), 2)
        accepted = intake.read_admitted(self.snapshot / "admitted.jsonl")
        self.assertEqual(len(accepted), 108)
        self.assertEqual(len({r["family_id"] for r in accepted}), 36)
        self.assertEqual({r["review_status"] for r in accepted}, {"pending"})
        self.assertEqual({r["disposition"] for r in accepted}, {"classify"})
        self.assertFalse(any({"prediction", "final_label", "label_state", "messages"} & set(r) for r in accepted))
        quarantine = guard.strict_rows(self.snapshot / "quarantine.jsonl")
        excluded = {key for q in quarantine for key in q["ids"]}
        self.assertEqual(len(excluded), 100)
        self.assertFalse(excluded & {r["id"] for r in accepted})
        self.assertEqual(self.stats["sides"]["claude"]["models"],
                         {"MiniMax-M3.1-Flash": 100, "MiniMax-M3": 8})
        for row in accepted:
            if row["source"] == "claude_synthetic":
                self.assertEqual(row["generator_model"], "MiniMax-M3.1-Flash" if row["id"].endswith("-1")
                                 else "MiniMax-M3")

    def test_duplicate_key_encoding_nonfinite_and_nonobjects(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "bad.jsonl"
            for data in (b'{"a":{"x":1,"x":2}}', b'{"x":NaN}', b'{"x":1e999}', b'{"x":"\xff"}',
                         b'[]', b'\n', b'\xef\xbb\xbf{}'):
                file.write_bytes(data)
                with self.subTest(data=data), self.assertRaises(ValueError):
                    guard.strict_rows(file)

    def test_provenance_status_and_challenge_gate(self):
        for change in ({"source": "claude_synthetic"}, {"generator_model": "MiniMax-M3"},
                       {"review_status": "teacher_pseudo"}, {"review_status": "human_approved"},
                       {"review_status": "agent_review"}, {"prediction": "info"}, {"label_state": "pending"},
                       {"risk_trigger": False}, {"risk_review_status": "approved"}, {"policy_version": "old"},
                       {"context": {"label": "info"}}, {"disposition": "clarify"}, {"proposed_label": None},
                       {"tags": ["risk_challenge"]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                intake.validate({**self.sample, **change}, "gpt", self.card)
        raw = dict(self.sample)
        raw.pop("generator_model")
        with self.assertRaises(ValueError):
            intake.validate(raw, "gpt", self.card)

    def test_family_incomplete_cross_partition_and_mixed_models(self):
        family = [r for r in self.data if r["family_id"] == self.data[0]["family_id"]]
        intake.validate_family(family)
        for rows in (family[:2], family + family[:1],
                     family[:2] + [{**family[-1], "partition": "dev-v2"}],
                     family[:2] + [{**family[-1], "generator_model": "other"}],
                     family[:2] + [{**family[-1], "scenario": "different"}]):
            with self.assertRaises(ValueError):
                intake.validate_family(rows)

    def test_duplicate_and_near_duplicate(self):
        row = self.data[0]
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            intake.by_id([row, row])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            intake.duplicates([{**row, "id": "renamed", "user_input": row["user_input"] + "？"}], [row])
        one = {**row, "user_input": "在哪里办理门诊挂号才能选到周三的预约号"}
        two = {**one, "id": "another", "family_id": "another", "user_input": one["user_input"] + "呢"}
        hits = intake.duplicates([two], [one])
        self.assertTrue(hits and all(not h["same_family"] for h in hits))

    def test_history_stage_and_clarification(self):
        row = self.data[0]
        assistant = {"role": "assistant", "content": "您已经预约成功"}
        guard.check_dialogue({**row, "context": {"stage": "registered"}, "history": [assistant]})
        for change in ({"history": [assistant, assistant]}, {"history": [{"role": "user"}]},
                       {"history": [assistant], "context": {"stage": "unregistered"}},
                       {"history": [], "user_input": "那个"}, {"tags": ["clarification"]}):
            with self.assertRaises(ValueError):
                guard.check_dialogue({**row, **change})

    def test_reserved_pool_and_blind_in_memory_gate(self):
        rows = deepcopy(self.data)
        denylist = guard.exclusions()
        self.assertEqual(len(denylist), 201)
        self.assertTrue(all(set(r) == {"id", "family_id", "input_fingerprint", "normalized_sha256",
                                       "scenario_sha256", "split"} for r in denylist))
        for split in ("dev", "eval"):
            rows[0]["family_id"] = next(r["family_id"] for r in denylist if r["split"] == split)
            with self.assertRaisesRegex(ValueError, "reserved"):
                blind(rows, self.snapshot / "unexpected")
            with self.assertRaisesRegex(ValueError, "reserved"):
                packets.write_packets(rows[:1], self.snapshot / "unexpected", scope="train-v1")

    def test_no_mixed_file_read_during_generation_or_review(self):
        original = Path.open
        forbidden = {guard.ROOT / "candidates/validated.jsonl", guard.ROOT / "eval/eval.jsonl",
                     guard.E1 / "dev.jsonl", guard.E1 / "teacher_eval_reference.jsonl"}
        def monitor(path, *args, **kwargs):
            if path.resolve() in forbidden:
                self.fail("generation touched a protected file")
            return original(path, *args, **kwargs)
        with patch.object(Path, "open", monitor), TemporaryDirectory() as temp:
            out = Path(temp)
            for path in (*forbidden, out / "unknown.jsonl"):
                with self.assertRaisesRegex(ValueError, "allowlist"):
                    packets._generation_path(path, "train-v1")
            blind(self.snapshot / "reviewable.jsonl", out / "blind")
            files = [guard.TASKS / "output" / name for name in (
                "gpt/train-v1-part1.jsonl", "claude/train-v1-part1.jsonl", "claude/train-v1-part2.jsonl")]
            stats = packets.clean_generation(files, "train-v1", out / "clean")
            self.assertEqual(stats["by_disposition"]["classify"], 108)
            self.assertEqual(len(packets.read_packet(out / "clean/packet")), 108)

    def test_manifest_mutation_cannot_be_silently_reused(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "intake"
            intake.prepare(out)
            file = out / "manifest.json"
            manifest = json.loads(file.read_text(encoding="utf8"))
            manifest["trainable"] = 108
            file.write_text(json.dumps(manifest), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "modified admission"):
                intake.read_admitted(out / "admitted.jsonl")
        with patch.dict(guard.PINS, {"data/E1/manifest.json": "0" * 64}):
            with self.assertRaisesRegex(ValueError, "manifest"):
                guard.train_pool()
        with patch.dict(intake.RECEIPTS, {"gpt/quality.json": "0" * 64}):
            with self.assertRaisesRegex(ValueError, "manifest"):
                intake.screen()

    def test_raw_cleaner_refuses_unregistered_model_or_incomplete_group(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            path = out / "fixture.jsonl"
            rows = [intake.as_raw(r) for r in self.data if r["family_id"] == self.data[0]["family_id"]]
            write_jsonl(path, rows[:2])
            report = packets.clean_generation([path], "train-v1", out / "partial", fixture_root=out)
            self.assertEqual(report["by_disposition"]["classify"], 0)
            write_jsonl(path, [{**r, "generator_model": "MiniMax-M3", "generation_batch": "p3gpt04",
                                "id": f"mvp-p3gpt04-02-{n}", "family_id": "mvp-p3gpt04-02"}
                               for n, r in enumerate(rows, 1)])
            report = packets.clean_generation([path], "train-v1", out / "conflict", fixture_root=out)
            self.assertEqual(report["quarantine_events"], 3)
            self.assertEqual({r["reason"] for r in guard.strict_rows(out / "conflict/quarantine.jsonl")},
                             {"generator_provider_mismatch"})
