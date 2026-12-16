"""All transports are local fakes. No credential or network dependency."""

from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from distillation_mvp.contract import POLICY_VERSION, input_fingerprint, input_payload
from distillation_mvp.p3_providers import (
    blind_request, collect, from_jev, import_results, read_cache, validate_record,
)
from distillation_mvp.teacher import CapturedResponse, teacher_request


def candidate(key="mvp-t01-01-1", user_input="怎么查门诊的开放时间？"):
    return {
        "id": key, "user_input": user_input, "history": [], "context": {"stage": "unknown"},
        "policy_version": POLICY_VERSION, "disposition": "classify", "proposal": "triage",
        "source": "codex_synthetic", "family_id": "family", "final_label": "preconsult",
        "teachers": {"jev": {"prediction": "other"}},
    }


def gpt(text="info", finish="stop"):
    return {"model": "gpt-x", "usage": {"total_tokens": 8},
            "choices": [{"message": {"content": text}, "finish_reason": finish}]}


def claude(text="info", stop="end_turn"):
    return {"model": "claude-x", "usage": {"output_tokens": 1},
            "content": [{"type": "text", "text": text}], "stop_reason": stop}


def jev(row, label="info"):
    return {
        "id": row["id"], "input_fingerprint": input_fingerprint(row), "policy_version": POLICY_VERSION,
        "source": "jev_live", "event": "attempt_finished", "requested_model": "jev",
        "teacher_model": "jev-2.0", "prediction": label, "format_valid": True,
        "collection_status": "ok", "http_status": 200,
        "raw_response": {"code": 0, "data": {"model": "jev-2.0", "answers": {"intent": {"choice": label}}}},
    }


def manual(row):
    return {
        "sample_id": row["id"], "input_fingerprint": input_fingerprint(row), "policy_version": POLICY_VERSION,
        "provider": "gpt", "model_version": "gpt-x", "raw_response": "info",
    }


class ProviderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "input.jsonl"
        self.cache = self.path.with_name("cache.jsonl")
        self.rows = [candidate(), candidate("two", "哪个门进去？")]

    def write(self, *records):
        self.path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    def ingest(self, *records):
        self.write(*records)
        return import_results(self.rows, self.path, "gpt", "gpt-x", self.cache)

    def test_blind_envelopes_and_same_rules(self):
        row = self.rows[0]
        row["history"] = [{"role": "assistant", "content": "有什么需要？"}]
        blind = blind_request(row)
        question = teacher_request(row, "jev")["questions"]["intent"]
        self.assertEqual(blind, {"state": input_payload(row), "criteria": question["criteria"],
                                 "instructions": question["instructions"]})
        requests = {}
        for provider, raw in (("gpt", gpt()), ("claude", claude())):
            sender = Mock(return_value=raw)
            record, = collect([row], provider, raw["model"], self.path.with_name(provider),
                              budget=1, send=sender)
            self.assertEqual(record["source"], "fixture")
            self.assertTrue(validate_record(record))
            self.assertEqual(record["usage"], raw["usage"])
            payload, = sender.call_args.args
            requests[provider] = payload
            self.assertEqual(json.loads(payload["messages"][-1]["content"]), blind["state"])
            for hidden in ("proposal", "family_id", "teachers", "final_label", row["id"]):
                self.assertNotIn(hidden, json.dumps(payload))
        self.assertEqual(requests["gpt"]["messages"][0]["content"], requests["claude"]["system"])

    def test_reject_nested_answer_and_non_classifications(self):
        row = self.rows[0]
        for changes in (
            {"context": {"prediction": "info"}}, {"user_input": "other"},
            {"history": [{"role": "user", "content": "问路", "prediction": "info"}]},
            {"disposition": "clarify"}, {"disposition": "high_risk"},
        ):
            with self.assertRaises(ValueError):
                blind_request({**row, **changes})

    def test_historical_jev_requires_bound_live_result(self):
        row = self.rows[0]
        event = jev(row)
        self.write({**event, "event": "attempt_started"}, event)
        before = self.path.read_bytes()
        result, = from_jev(self.rows, self.path)
        self.assertTrue(validate_record(result))
        self.assertEqual(result["model_version"], "jev-2.0")
        self.assertEqual(self.path.read_bytes(), before)
        for changes in (
            {"input_fingerprint": "f" * 64}, {"source": "jev_mock"}, {"http_status": 429},
            {"teacher_model": "other"}, {"policy_version": "old"}, {"prediction": "triage"},
            {"collection_status": "error"}, {"format_valid": False}, {"error": "failure"},
        ):
            self.write({**event, **changes})
            result, = from_jev(self.rows, self.path)
            self.assertFalse(validate_record(result), changes)
        self.write(event, jev(row, "triage"))
        self.assertEqual(from_jev(self.rows, self.path)[0]["error"], "conflicting_jev_results")

    def test_import_shards_idempotent_and_conflicts_fail_closed(self):
        first, second = map(manual, self.rows)
        result, = self.ingest(first)
        self.assertTrue(validate_record(result))
        self.assertEqual(result["source"], "manual_import")
        before = self.cache.read_bytes()
        self.ingest(first, first)
        self.assertEqual(before, self.cache.read_bytes())
        for changes in ({"raw_response": "other"}, {"model_version": "new"}, {"provider": "claude"},
                        {"policy_version": "old"}, {"sample_id": "unknown"}, {"source": "fixture"}):
            with self.assertRaises(ValueError):
                self.ingest(second, {**first, **changes})
            self.assertEqual(before, self.cache.read_bytes())
        self.assertEqual(len(self.ingest(second)), 2)
        self.assertFalse(validate_record({**result, "prediction": "triage"}))

    def test_import_mismatches_can_be_corrected(self):
        first = manual(self.rows[0])
        for changes, reason in (
            ({"input_fingerprint": "a" * 64}, "fingerprint_mismatch"),
            ({"raw_response": "info。"}, "invalid_output"),
            ({"raw_response": ["info"]}, "invalid_output"),
            ({"prediction": "triage"}, "prediction_mismatch"),
            ({"error": "failed"}, "reported_failure"),
        ):
            result, = self.ingest({**first, **changes})
            self.assertEqual(result["error"], reason)
            self.assertFalse(validate_record(result))
        self.assertTrue(validate_record(self.ingest(first)[0]))

    def test_cumulative_budget_dedup_replay_and_cache_scope(self):
        rows = [*self.rows, candidate("duplicate"), {**candidate("special"), "disposition": "clarify"}]
        sender = Mock(return_value=gpt())
        first = collect(rows, "gpt", "gpt-x", self.cache, budget=1, send=sender)
        self.assertEqual([r["sample_id"] for r in first], [self.rows[0]["id"], "duplicate"])
        self.assertEqual(first, collect(rows, "gpt", "gpt-x", self.cache, budget=1, send=sender))
        self.assertEqual(sender.call_count, 1)
        full = collect(rows, "gpt", "gpt-x", self.cache, budget=2, send=sender)
        self.assertEqual(sender.call_count, 2)
        self.assertEqual(full, read_cache(rows, "gpt", "gpt-x", self.cache))
        self.assertEqual(len(full), 3)
        for provider, model in (("claude", "gpt-x"), ("gpt", "gpt-y")):
            with self.assertRaises(ValueError):
                read_cache(rows, provider, model, self.cache)
        with self.assertRaises(ValueError):
            self.ingest(manual(self.rows[0]))
        changed = candidate(user_input="什么时候上班？")
        mismatch, = collect([changed], "gpt", "gpt-x", self.cache, budget=3, send=sender)
        self.assertEqual(mismatch["error"], "fingerprint_mismatch")
        self.assertEqual(sender.call_count, 2)

    def test_timeout_and_pending_attempts_not_retried_by_default(self):
        sender = Mock(side_effect=[TimeoutError(), KeyboardInterrupt(), gpt()])
        def run(budget=3, retry=False):
            return collect(self.rows[:1], "gpt", "gpt-x", self.cache, budget=budget,
                           retry_failed=retry, send=sender)
        self.assertEqual(run()[0]["error"], "timeout")
        self.assertEqual(run()[0]["error"], "timeout")
        with self.assertRaises(KeyboardInterrupt):
            run(retry=True)
        with self.cache.open("ab") as handle:
            handle.write(b'{"incomplete":')
        self.assertEqual(run()[0]["error"], "attempt_pending")
        self.assertEqual(run(2, True)[0]["error"], "attempt_pending")
        self.assertEqual(sender.call_count, 2)
        self.assertTrue(validate_record(run(retry=True)[0]))
        self.assertEqual(sender.call_count, 3)

    def test_invalid_or_failed_api_response_stops_further_spend(self):
        cases = [
            ("gpt", RuntimeError("HTTP_503")), ("gpt", CapturedResponse(429, gpt())),
            ("gpt", gpt("info", "length")), ("claude", claude("other", "max_tokens")),
            ("claude", claude("info\nother")), ("gpt", gpt("INFO")), ("gpt", {"model": "other"}),
            ("gpt", {**gpt(), "error": "failed"}), ("claude", {"model": "claude-x", "content": []}),
        ]
        for index, (provider, raw) in enumerate(cases):
            sender = Mock(side_effect=[raw])
            record, = collect(self.rows, provider, provider + "-x", self.path.with_name(str(index)),
                              budget=2, send=sender)
            self.assertFalse(validate_record(record))
            self.assertIsNone(record["prediction"])
            self.assertTrue(record["error"])
            self.assertEqual(sender.call_count, 1)

    @patch("distillation_mvp.p3_providers.urllib.request.build_opener")
    @patch.dict("os.environ", {}, clear=True)
    def test_live_guards_and_manual_cache_suppress_transport(self, opener):
        for options in ({"budget": 1}, {"budget": 1, "authorize_live": True},
                        {"budget": 0, "authorize_live": True}, {"budget": -1}):
            with self.assertRaises(ValueError):
                collect(self.rows, "gpt", "gpt-x", self.cache, **options)
        self.ingest(*map(manual, self.rows))
        with patch.dict("os.environ", {"OPENAI_API_KEY": "dummy"}):
            results = collect(self.rows, "gpt", "gpt-x", self.cache, budget=2, authorize_live=True)
        self.assertEqual(len(results), 2)
        opener.assert_not_called()

    @patch("distillation_mvp.p3_providers.urllib.request.build_opener")
    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key", "ANTHROPIC_API_KEY": "test-key"})
    def test_wire_adaptation_and_redaction_using_local_streams(self, opener):
        for provider, raw in (("gpt", gpt()), ("claude", claude())):
            stream = BytesIO(json.dumps({**raw, "echo": "test-key"}).encode())
            stream.status = 200
            opener.return_value.open.return_value = stream
            cache = self.path.with_name(provider)
            record, = collect(self.rows, provider, raw["model"], cache, budget=1, authorize_live=True)
            self.assertTrue(validate_record(record))
            self.assertNotIn("test-key", cache.read_text(encoding="utf-8"))
            req, = opener.return_value.open.call_args.args
            self.assertNotIn("test-key", req.data.decode())
            self.assertIn("test-key", str(req.headers))


if __name__ == "__main__":
    unittest.main()
