"""Offline-only fixtures. No credential, provider call or persistent training data."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from distillation_mvp import p3_jev as job
from distillation_mvp.contract import LABELS, POLICY_VERSION, input_fingerprint, load_jsonl
from distillation_mvp.p3_consensus import reconcile
from distillation_mvp.teacher import CollectionConfig, Collector, mock_response, teacher_request


def queued(families=8, gpt_only=False):
    result = []
    for i in range(families):
        for v in range(1, 4):
            gpt = i < 4 or gpt_only
            row = {
                "id": f"test-{i}-{v}", "family_id": f"test-{i}", "partition": "train-v1",
                "source": "gpt_synthetic" if gpt else "claude_synthetic",
                "generator_model": "GPT-6 (Codex)" if gpt else "MiniMax-M3.1-Flash",
                "policy_version": POLICY_VERSION, "user_input": f"请问{i}号楼第{v}层在哪",
                "history": [{"role": "user", "content": "我想问路"},
                            {"role": "assistant", "content": "要去哪里呢"}] if v == 2 else [],
                "context": {}, "proposed_label": LABELS[i % 4], "tags": ["asr"] if v == 2 else [],
                "review_status": "pending", "disposition": "classify",
                "risk_trigger": None, "risk_review_status": "not_assessed",
            }
            result.append({**row, "input_fingerprint": input_fingerprint(row)})
    return result


def wire_events(row):
    # In-memory protocol examples, never submitted to the collector or saved as live evidence.
    common = {"id": row["id"], "input_fingerprint": input_fingerprint(row), "policy_version": POLICY_VERSION,
              "source": "jev_live", "requested_model": "jev", "retry": 0}
    start = {**common, "event": "attempt_started", "collection_status": "pending"}
    finish = {**common, "event": "attempt_finished", "collection_status": "ok",
              "format_valid": True, "http_status": 200, "prediction": "info", "teacher_model": "jev-TEST",
              "raw_response": {"data": {"model": "jev-TEST", "answers": {"intent": {"choice": "info"}}}}}
    return start, finish


def accepted_examples(rows):
    events = [event for row in rows for event in wire_events(row)]
    ready, _, _ = job.inspect_ledger(rows, events)
    results = list(ready.values())
    for row in rows:
        for provider in ("gpt", "claude"):
            results.append({"provider": provider, "sample_id": row["id"], "policy_version": POLICY_VERSION,
                            "input_fingerprint": row["input_fingerprint"], "source": "manual_import",
                            "requested_model": provider + "-test", "model_version": provider + "-test",
                            "prediction": "info", "raw_response": "info", "error": None,
                            "format_valid": True, "usage": None})
    queues, _ = reconcile(rows, results)
    return queues["accepted"], ready


class JevPlanningTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root / "plan"
        self.rows = queued()

    def test_smoke_and_expansion_form_one_unlabelled_queue(self):
        meta = job.prepare(self.rows, "input-hash", self.plan)
        self.assertEqual(meta, job.prepare(self.rows, "input-hash", self.plan))
        self.assertEqual(meta["authorized_attempts"], 0)
        self.assertEqual(meta["estimated_credits_no_retries"], 24)
        all_rows = [r for name in meta["execution_order"] for r in load_jsonl(self.plan / name)]
        self.assertCountEqual([r["id"] for r in all_rows], [r["id"] for r in self.rows])
        smoke = [r for r in self.rows if r["id"] in {s["id"] for s in all_rows[:5]}]
        self.assertEqual(len({r["family_id"] for r in smoke}), 5)
        self.assertEqual({r["proposed_label"] for r in smoke}, set(LABELS))
        self.assertEqual(len({r["source"] for r in smoke}), 2)
        for row in all_rows:
            self.assertNotIn("proposed_label", row)
            self.assertEqual(set(teacher_request(row, "jev")["state"]), {"user_input", "history", "context"})

    def test_immutable_admission_plan_and_protected_directories(self):
        job.prepare(self.rows, "first", self.plan)
        with self.assertRaises(ValueError):
            job.prepare(self.rows, "changed", self.plan)
        (self.plan / "smoke.jsonl").write_text("{}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            job.prepare(self.rows, "first", self.plan)
        for path in (job.E1, job.ROOT / "eval" / "output"):
            with self.assertRaises(ValueError):
                job._target(path)

    def test_one_source_96_has_disjoint_5_50_41_batches(self):
        meta = job.prepare(queued(32, gpt_only=True), "digest", self.plan)
        self.assertEqual([meta["outputs"][file]["rows"] for file in meta["execution_order"]], [5, 50, 41])
        self.assertEqual(meta["generator_models"], {"GPT-6 (Codex)": 96})

    def test_no_implicit_fiat_rate_or_double_counted_smoke(self):
        meta = job.prepare(queued(32), "digest", self.plan)
        budget = job.estimate(meta)
        self.assertIsNone(budget["currency"])
        self.assertEqual(budget["total"], {"requests": 96, "credits": "96", "fiat_cost": None})
        quoted = job.estimate(meta, credits_per_request="1.5", cost_per_credit="0.07", currency="CNY")
        self.assertEqual(quoted["smoke"]["fiat_cost"], "0.525")
        self.assertEqual(quoted["expansion"]["requests"], 91)
        self.assertEqual(quoted["total"]["fiat_cost"], "10.080")
        self.assertEqual(sum(r["requests"] for r in quoted["batches"]), 96)
        self.assertEqual(quoted["authorized_attempts"], 0)
        for options in ({"credits_per_request": "NaN"}, {"cost_per_credit": "1"}, {"currency": "USD"},
                        {"credits_per_request": 0}, {"cost_per_credit": "-0.1", "currency": "CNY"},
                        {"cost_per_credit": "Inf", "currency": "CNY"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                job.estimate(meta, **options)

    def test_partial_mock_budget_resumes_only_remaining_rows(self):
        job.prepare(self.rows, "input", self.plan)
        rows = load_jsonl(self.plan / "smoke.jsonl")
        sender = Mock(side_effect=mock_response)
        for cap, expected in [(2, 2), (3, 3), (5, 0)]:
            cfg = CollectionConfig("jev_mock", "jev", cap, 1, max_rate_retries=0)
            result = Collector(cfg, self.root / "mock.jsonl", sender).run(rows)
            self.assertEqual(result["attempts_this_run"], expected)
            self.assertEqual(result["live_attempts_this_run"], 0)
        self.assertEqual(sender.call_count, len(rows))
        self.assertEqual(result["selected_candidate_statuses"], {"ok": len(rows)})

    def test_supplement_preserves_individual_model_versions(self):
        first, second, third = self.rows[-3:]
        for row in (first, second, third):
            row["generation_batch"] = "p3claude25"
        for row in (second, third):
            row["generator_model"] = "MiniMax-M3"
        report = job.prepare(self.rows, "digest", self.plan)
        self.assertEqual(report["generator_models"]["MiniMax-M3.1-Flash"], 10)
        self.assertEqual(report["generator_models"]["MiniMax-M3"], 2)
        first["generator_model"] = "MiniMax-M3"
        with self.assertRaises(ValueError):
            job._check(self.rows)

    def test_rehearsal_persists_counts_only(self):
        plan = job.prepare(self.rows, "digest", self.plan)
        out = self.root / "counts"
        result = job.rehearse(self.plan, plan, out)
        self.assertEqual((result["first_attempts"], result["resume_attempts"], result["live_attempts"]),
                         (len(self.rows), 0, 0))
        self.assertEqual({f.name for f in out.iterdir()}, {"batches.jsonl", "manifest.json"})
        self.assertNotIn("prediction", (out / "batches.jsonl").read_text(encoding="utf-8"))

    def test_refuse_incomplete_duplicate_changed_pending_and_challenge(self):
        for changes in ({"review_status": "human_approved"}, {"disposition": "clarify"},
                        {"tags": ["high_risk"]}, {"risk_trigger": True}, {"review_status": "agent_review"},
                        {"generator_model": "MiniMax-M3.1-Flash"},
                        {"partition": "dev-v1"}, {"label_state": "teacher_pseudo"}, {"prediction": "info"},
                        {"id": self.rows[1]["id"]}, {"input_fingerprint": "0" * 64}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                job.prepare([{**self.rows[0], **changes}, *self.rows[1:]], "digest", self.plan)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            job.prepare(self.rows[:-1], "digest", self.plan)
        self.assertFalse(self.plan.exists())

    def test_real_collector_offline_retry_cache_and_mock_isolation(self):
        job.prepare(self.rows, "input", self.plan)
        smoke = load_jsonl(self.plan / "smoke.jsonl")
        ledger = self.root / "mock.jsonl"

        def collect(sender):
            config = CollectionConfig("jev_mock", "jev", 5, 1, max_rate_retries=0)
            return Collector(config, ledger, sender).run(smoke)

        failure = collect(Mock(side_effect=RuntimeError("HTTP_401")))
        self.assertEqual(failure["stopped_for"], "authentication_failed")
        sender = Mock(side_effect=mock_response)
        self.assertEqual(collect(sender)["attempts_this_run"], 5)
        resume = collect(sender)
        self.assertEqual((resume["attempts_this_run"], resume["attempts_in_ledger"]), (0, 6))
        self.assertEqual(sender.call_count, 5)
        with self.assertRaisesRegex(ValueError, "mock"):
            job.inspect_ledger(self.rows, load_jsonl(ledger))

    def test_uncertain_attempt_and_invalid_choice_never_become_other(self):
        start, finish = wire_events(self.rows[0])
        finish["raw_response"]["data"]["answers"]["intent"]["choice"] = None
        second = wire_events(self.rows[1])[0]
        ready, issues, count = job.inspect_ledger(self.rows, [start, finish, second])
        self.assertEqual(ready, {})
        self.assertEqual(count, 2)
        self.assertEqual([r["error"] for r in issues[:3]],
                         ["invalid_jev_result", "attempt_pending", "uncollected"])
        with self.assertRaisesRegex(ValueError, "unpaired"):
            job.inspect_ledger(self.rows, [finish])
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            job.inspect_ledger(self.rows, [{**start, "input_fingerprint": "bad"}])

    def test_no_direct_training_from_jev_or_agent_review(self):
        row = self.rows[0]
        accepted, ready = accepted_examples([row])
        with self.assertRaises(ValueError):
            job._new_sft([row], [], ready)
        item, = job._new_sft([row], accepted, ready)
        self.assertEqual(item["messages"][2]["content"], "info")
        self.assertNotEqual(item["messages"][2]["content"], row["proposed_label"])
        with self.assertRaisesRegex(ValueError, "differs"):
            job._new_sft([row], accepted, {row["id"]: {}})
        accepted[0]["teachers"]["gpt"]["source"] = "agent_review"
        with self.assertRaises(ValueError):
            job._new_sft([row], accepted, ready)

    def test_export_keeps_e1_in_order_and_rejects_incomplete_or_disputed_extension(self):
        accepted, ready = accepted_examples(self.rows)
        out = self.root / "extension"
        with patch.object(job, "_publish") as publish:  # Keep all simulated evidence in memory.
            job.export(self.rows, accepted, ready, out, {})
            destination, data, manifest = publish.call_args.args
            self.assertEqual(destination, out)
            self.assertEqual(data["train.jsonl"][:999], load_jsonl(job.E1 / "train.jsonl"))
            self.assertEqual(manifest["state_counts"]["train"], {"teacher_pseudo": 999, "teacher_consensus": 24})
        with self.assertRaisesRegex(ValueError, "complete"):
            job.export(self.rows, accepted[:-1], ready, out, {})
        accepted[0]["teachers"]["gpt"].update(prediction="other", raw_response="other")
        with self.assertRaises(ValueError):
            job.export(self.rows, accepted, ready, out, {})
        self.assertFalse(out.exists())

    def test_e1_manifest_pin_and_read_only_train_prefix(self):
        rows, digest, _ = job._e1_train()
        self.assertEqual(len(rows), 999)
        self.assertEqual(job.sha256(job.E1 / "train.jsonl"), digest)
        with patch.object(job, "E1_DIGEST", "f" * 64), self.assertRaisesRegex(ValueError, "manifest"):
            job._e1_train()


if __name__ == "__main__":
    unittest.main()
