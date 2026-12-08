import argparse
from contextlib import redirect_stderr
from io import BytesIO, StringIO
import json
from decimal import Decimal
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from intent_lab import request_json

from distillation_mvp.contract import POLICY_VERSION, input_fingerprint, input_payload
from distillation_mvp.teacher import (
    CapturedResponse, CollectionConfig, Collector, audit_historical, ledger_lock, parse_response,
    read_ledger, redact_credentials, run_cli, teacher_request,
)


ROOT = Path(__file__).resolve().parents[2]


def candidate(row_id, user_input="怎么查门诊的开放时间", disposition="classify"):
    return {
        "id": row_id, "family_id": "family-1", "user_input": user_input, "history": [],
        "context": {"stage": "unknown", "active_task": None}, "source": "codex_synthetic",
        "policy_version": POLICY_VERSION, "disposition": disposition, "proposal": "triage",
    }


def answer():
    return {"data": {"model": "response-fixture", "answers": {"intent": {"choice": "info"}},
                     "usage": {"input_tokens": 6}, "credits": {"charged": 1, "remaining": 100}}}


class TeacherTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.ledger = Path(directory.name) / "teacher.jsonl"

    def collect(self, rows, send, budget=5, **options):
        config = CollectionConfig("jev_mock", "jev", budget, options.pop("concurrency", 1),
                                  backoff_seconds=0, **options)
        return Collector(config, self.ledger, send).run(rows)

    def test_historical_responses_parse_with_same_predictions(self):
        report = audit_historical([ROOT / "reports/jev_seed.jsonl", ROOT / "reports/jev_context_v0.2.jsonl"])
        for file in report["files"].values():
            self.assertGreater(file["matching_predictions"], 0)
            self.assertEqual(file.get("invalid_or_mismatching_answers", 0), 0)
        self.assertEqual(report["live_attempts"], 0)

    def test_request_uses_frozen_state_and_excludes_proposal(self):
        row = candidate("example")
        request = teacher_request(row, "jev")
        self.assertEqual(request["state"], input_payload(row))
        self.assertNotIn("proposal", json.dumps(request))
        self.assertEqual(parse_response(answer())["prediction"], "info")
        self.assertFalse(parse_response({"data": {"answers": {"intent": {"choice": "clarify"}}}})["format_valid"])

    def test_dedup_resume_and_exclusions(self):
        rows = [candidate("one"), candidate("duplicate"), candidate("different", "能从哪个门进去"),
                candidate("clarify", "刚说的那个", "clarify"), candidate("risk", "需要马上找人帮忙", "high_risk")]
        send = Mock(return_value=answer())
        report = self.collect(rows, send, concurrency=3, cost_per_attempt=Decimal("0.02"), cost_currency="CNY")
        self.assertEqual(report["attempts_this_run"], 2)
        self.assertEqual(send.call_count, 2)
        self.assertEqual(report["excluded_by_disposition"], {"clarify": 1, "high_risk": 1})
        self.assertEqual(report["estimated_cost_for_attempts_this_run"], "0.04")
        self.assertEqual(report["provider_credits_charged_in_ledger"], "2")
        self.assertEqual(report["last_reported_provider_credits_remaining"], "100")
        self.assertEqual(report["usage_tokens_in_ledger"], {"input_tokens": 12})
        latest = {event["id"]: event for event in read_ledger(self.ledger)}
        self.assertEqual(latest["duplicate"]["deduplicated_from"], "one")
        self.assertEqual(latest["one"]["input_fingerprint"], input_fingerprint(rows[0]))
        self.assertEqual(latest["one"]["raw_response"], answer())
        self.assertEqual(latest["one"]["prediction"], "info")
        self.assertEqual(self.collect(rows, send)["attempts_this_run"], 0)
        self.assertEqual(send.call_count, 2)

    def test_rate_limit_attempt_counts_across_resume(self):
        send = Mock(side_effect=[RuntimeError("HTTP_429"), {"error": {"code": "rate_limited"}}, answer()])
        rows = [candidate("one")]
        for attempts_total in range(1, 4):
            report = self.collect(rows, send, budget=1)
            self.assertEqual(report["attempts_in_ledger"], attempts_total)
        self.assertEqual(read_ledger(self.ledger)[-1]["collection_status"], "ok")
        self.assertEqual(self.collect(rows, send)["attempts_this_run"], 0)

    def test_auth_billing_and_unclassified_client_rejection_halt(self):
        rows = [candidate("one"), candidate("two", "换一个入口")]
        responses = [
            (RuntimeError("HTTP_401"), "authentication_failed"),
            (RuntimeError("HTTP_402"), "payment_required"),
            ({"data": {"error": {"code": "insufficient_balance"}}}, "payment_required"),
            (RuntimeError("HTTP_400"), "request_rejected_http_400"),
        ]
        for index, (response, status) in enumerate(responses):
            with self.subTest(status=status):
                self.ledger = self.ledger.with_name(f"teacher-{index}.jsonl")
                send = Mock(side_effect=[response])
                report = self.collect(rows, send)
                self.assertEqual(report["stopped_for"], status)
                self.assertEqual(report["attempts_this_run"], 1)
                send.assert_called_once()

    def test_uncertain_transport_or_missing_finish_is_not_replayed(self):
        rows = [candidate("one")]
        sender = Mock(side_effect=[TimeoutError()])
        self.collect(rows, sender)
        events = read_ledger(self.ledger)
        self.assertEqual(events[-1]["error"], "transport_outcome_unknown")
        self.assertEqual(self.collect(rows, sender)["attempts_this_run"], 0)
        self.ledger.write_text(json.dumps(events[0]) + "\n" + '{"partial":', encoding="utf-8")
        report = self.collect(rows, sender)
        self.assertEqual(report["selected_candidate_statuses"], {"pending": 1})
        self.assertEqual(report["attempts_this_run"], 0)
        sender.assert_called_once()

    def test_exhausted_balance_stops_after_retaining_valid_answer(self):
        raw = answer()
        raw["data"]["credits"]["remaining"] = 0
        send = Mock(return_value=raw)
        report = self.collect([candidate("one"), candidate("two", "换一个入口")], send)
        send.assert_called_once()
        self.assertEqual(report["stopped_for"], "provider_credits_exhausted")
        self.assertEqual(report["last_reported_provider_credits_remaining"], "0")
        self.assertEqual(read_ledger(self.ledger)[-1]["prediction"], "info")

    def test_changed_id_and_mixed_ledger_source_are_rejected(self):
        row = candidate("one")
        sender = Mock(return_value=answer())
        self.collect([row], sender)
        with self.assertRaisesRegex(ValueError, "changed fingerprint"):
            self.collect([candidate("one", "能改到下午吗")], sender)
        with self.assertRaisesRegex(ValueError, "ledger source"):
            Collector(CollectionConfig("jev_live", "jev", 1, 1), self.ledger, sender).run([row])
        sender.assert_called_once()

    def test_concurrent_ledger_writer_is_rejected(self):
        with ledger_lock(self.ledger):
            with self.assertRaisesRegex(ValueError, "ledger lock"):
                with ledger_lock(self.ledger):
                    self.fail("a competing writer acquired the lock")

    def test_raw_redaction(self):
        secret = "mock-key-123"
        self.assertEqual(redact_credentials({"auth": ["Bearer mock-key-123"]}, secret),
                         {"auth": ["Bearer [REDACTED]"]})

    def test_live_cli_requires_explicit_authorization(self):
        args = argparse.Namespace(
            command="collect", mode="live", authorize_live=False,
            input=self.ledger.with_name("input.jsonl"), ledger=self.ledger, report=self.ledger.with_suffix(".json"),
            model="jev", budget=5, concurrency=1, limit=5, max_rate_retries=0, backoff_seconds=0,
            timeout=60, cost_per_attempt=None, cost_currency=None,
        )
        with self.assertRaisesRegex(ValueError, "explicit budget authorization"):
            run_cli(args)
        self.assertFalse(self.ledger.exists())

    def test_urllib_opt_in_captures_error_and_successful_non_json_bodies(self):
        url = "https://example.invalid/fixture"
        service_error = HTTPError(url, 402, "Payment Required", {}, BytesIO(b"payment required fixture"))
        success = BytesIO(b"info")
        success.status = 200
        with patch("intent_lab.urllib.request.build_opener") as build:
            build.return_value.open.side_effect = [service_error, success, service_error]
            self.assertEqual(request_json(url, {}, capture_response=True), (402, "payment required fixture"))
            self.assertEqual(request_json(url, {}, capture_response=True), (200, "info"))
            with self.assertRaisesRegex(RuntimeError, "^HTTP_402$"):
                request_json(url, {})

    def test_powershell_opt_in_framing_preserves_legacy_behavior(self):
        url = "https://example.invalid/fixture"
        runs = [
            subprocess.CompletedProcess([], 0, '402\n{"error":"payment required"}', ""),
            subprocess.CompletedProcess([], 1, "", "HTTP_402"),
            subprocess.CompletedProcess([], 0, '{"fixture":true}', ""),
        ]
        with patch("intent_lab.shutil.which", return_value="pwsh"), patch("intent_lab.subprocess.run", side_effect=runs):
            self.assertEqual(request_json(url, {}, transport="powershell", capture_response=True),
                             (402, '{"error":"payment required"}'))
            with self.assertRaisesRegex(RuntimeError, "^HTTP_402$"):
                request_json(url, {}, transport="powershell")
            self.assertEqual(request_json(url, {}, transport="powershell"), {"fixture": True})

    def test_captured_non_json_is_retained_without_becoming_label(self):
        body = "info"
        summary = self.collect([candidate("one")], Mock(return_value=CapturedResponse.from_wire(200, body, "")))
        event = read_ledger(self.ledger)[-1]
        self.assertEqual(event["raw_response"], body)
        self.assertEqual(event["http_status"], 200)
        self.assertEqual(event["collection_status"], "error")
        self.assertEqual(summary["attempt_results_this_run"], {"invalid_response_object": 1})

    def test_captured_nonfinite_extras_do_not_lose_a_valid_prediction(self):
        json_with_extras = json.dumps(answer())[:-1] + ', "nan":NaN, "overflow":1e999}'
        response = CapturedResponse.from_wire(200, json_with_extras, "")
        self.collect([candidate("one")], Mock(return_value=response))
        event = read_ledger(self.ledger)[-1]
        self.assertEqual(event["prediction"], "info")
        self.assertEqual(event["raw_response"]["nan"], "NaN")
        self.assertEqual(event["raw_response"]["overflow"], "inf")

    def test_captured_error_redacts_before_write_and_prints_only_status(self):
        args = argparse.Namespace(
            command="collect", mode="live", authorize_live=True,
            input=self.ledger.with_name("input.jsonl"), ledger=self.ledger, report=self.ledger.with_suffix(".json"),
            model="jev", budget=5, concurrency=1, limit=5, max_rate_retries=0, backoff_seconds=0,
            timeout=60, cost_per_attempt=None, cost_currency=None, api_key_env="JEV_TEST_CREDENTIAL", transport="urllib",
        )
        rows = [candidate("one"), candidate("two", "门往哪边开")]
        args.input.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        # The provider can encode a billing failure inside a generic HTTP client error.
        error = '{"error":"insufficient credits", "diagnostic":"private body mock-key-123"}'
        stream = StringIO()
        with patch.dict("os.environ", {"JEV_TEST_CREDENTIAL": "mock-key-123"}), redirect_stderr(stream):
            with patch("distillation_mvp.teacher.request_json", return_value=(400, error)) as transport:
                self.assertEqual(run_cli(args), 2)
                transport.assert_called_once()
                self.assertTrue(transport.call_args.kwargs["capture_response"])
        event = read_ledger(self.ledger)[-1]
        self.assertEqual(event["http_status"], 400)
        self.assertEqual(event["raw_response"]["diagnostic"], "private body [REDACTED]")
        self.assertNotIn("mock-key-123", self.ledger.read_text(encoding="utf-8"))
        self.assertEqual(stream.getvalue().strip(), "teacher collection stopped: payment_required")


if __name__ == "__main__":
    unittest.main()
