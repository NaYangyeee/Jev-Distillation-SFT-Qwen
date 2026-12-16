"""Collect offline distillation labels with a bounded, resumable request ledger."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Event, Lock
from typing import Callable

from intent_lab import request_json

from .contract import LABELS, POLICY, POLICY_VERSION, input_fingerprint, input_payload, load_jsonl


JEV_URL = "https://jevstation.com/api/v1/systemone"


def teacher_request(row: dict, model: str) -> dict:
    return {
        "model": model,
        "state": input_payload(row),
        "questions": {"intent": {
            "type": "choice",
            "instructions": "\n".join(POLICY["rules"]),
            "criteria": POLICY["labels"],
        }},
    }


def parse_response(response: object) -> dict:
    if not isinstance(response, dict):
        return {"format_valid": False, "error": "invalid_response_object"}
    data = response.get("data", response)
    if not isinstance(data, dict):
        return {"format_valid": False, "error": "invalid_response_data"}
    answers = data.get("answers")
    answer = answers.get("intent") if isinstance(answers, dict) else None
    label = answer.get("choice") if isinstance(answer, dict) else None
    if not isinstance(label, str) or label not in LABELS:
        return {"format_valid": False, "error": "invalid_intent_choice"}
    return {
        "prediction": label,
        "format_valid": True,
        "teacher_model": data.get("model"),
        "usage": data.get("usage", response.get("usage")),
        "credits": data.get("credits", response.get("credits")),
    }


def response_status(response: object) -> str | None:
    if not isinstance(response, (dict, str)):
        return None
    fields = [response]
    if isinstance(response, dict):
        data = response.get("data")
        fields.extend((response.get("error"), data))
        if isinstance(data, dict):
            fields.append(data.get("error"))
    parts = []
    for field in fields:
        if isinstance(field, dict):
            parts.extend(str(field[key]) for key in (
                "code", "status", "statusCode", "message", "type", "error_description",
            ) if key in field)
        elif isinstance(field, str):
            parts.append(field)
    status = " ".join(parts).lower().replace("_", " ").replace("-", " ")
    if re.search(r"\b(?:401|403|unauthorized|forbidden|unauthenticated|invalid (?:api )?(?:key|token)|"
                 r"authentication (?:failed|error))\b|认证失败|鉴权失败", status):
        return "authentication_failed"
    if re.search(r"\b(?:402|payment required|(?:insufficient|not enough) (?:account )?(?:balance|funds|credits?|quota)|"
                 r"out of credits|quota exceeded)\b|余额不足|额度不足", status):
        return "payment_required"
    if re.search(r"\b(?:429|too many requests|rate limit(?:ed)?)\b", status):
        return "rate_limited"
    return None


def http_status_error(code: int) -> str | None:
    if 200 <= code < 300:
        return None
    if code in (401, 403):
        return "authentication_failed"
    if code == 402:
        return "payment_required"
    if code == 429:
        return "rate_limited"
    if 300 <= code < 500:
        return f"request_rejected_http_{code}"
    return f"transport_outcome_unknown_http_{code}"


def transport_status(exc: Exception) -> str:
    match = re.fullmatch(r"HTTP_(\d{3})", str(exc)) if isinstance(exc, RuntimeError) else None
    return (http_status_error(int(match.group(1))) if match else None) or "transport_outcome_unknown"


def redact_credentials(value: object, secret: str) -> object:
    if isinstance(value, dict):
        return {redact_credentials(key, secret): redact_credentials(item, secret) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_credentials(item, secret) for item in value]
    if isinstance(value, str) and secret:
        return value.replace(secret, "[REDACTED]")
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


@dataclass(frozen=True)
class CapturedResponse:
    http_status: int
    body: object

    @classmethod
    def from_wire(cls, status: int, body: str, secret: str):
        try:
            body = json.loads(body, parse_constant=str)
        except (ValueError, RecursionError):
            pass
        return cls(status, redact_credentials(body, secret))


def mock_response(payload: dict) -> dict:
    # Deterministic format fixture, deliberately independent of generator proposals.
    text = payload["state"]["user_input"]
    label = LABELS[sum(map(ord, text)) % len(LABELS)]
    return {"data": {"model": "offline-mock", "answers": {"intent": {"choice": label}}}}


@contextmanager
def ledger_lock(path: Path):
    """Serialize writers and let the OS release the lock after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise ValueError("another process holds the teacher ledger lock") from None
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("another process holds the teacher ledger lock") from None
        yield


def read_ledger(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r+b") as handle:
        rows = []
        while line := handle.readline():
            if not line.endswith(b"\n"):
                # An interrupted final append cannot complete a prior pending attempt.
                handle.truncate(handle.tell() - len(line))
                break
            rows.append(json.loads(line))
    return rows


@dataclass(frozen=True)
class CollectionConfig:
    source: str
    model: str
    budget: int
    concurrency: int
    limit: int | None = None
    max_rate_retries: int = 2
    backoff_seconds: float = 1.0
    cost_per_attempt: Decimal | None = None
    cost_currency: str | None = None


class Collector:
    def __init__(self, config: CollectionConfig, ledger: Path, send: Callable[[dict], object]):
        self.config = config
        self.ledger = ledger
        self.send = send
        self.lock = Lock()
        self.stop = Event()
        self.stop_reason = None
        self.attempts = 0
        self.responses = Counter()
        self.latest = {}
        self.fingerprints = {}

    def append(self, event: dict) -> None:
        try:
            with self.ledger.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except (OSError, ValueError):
            self.stop.set()
            raise
        self.latest[event["id"]] = event
        self.fingerprints[event["input_fingerprint"]] = event

    def base_event(self, row: dict) -> dict:
        return {
            "id": row["id"],
            "input_fingerprint": input_fingerprint(row),
            "policy_version": row["policy_version"],
            "source": self.config.source,
            "requested_model": self.config.model,
        }

    def attempt(self, row: dict, base: dict, retry: int) -> str:
        with self.lock:
            if self.stop.is_set() or self.attempts >= self.config.budget:
                return "deferred"
            self.attempts += 1
            self.append({**base, "collection_status": "pending", "event": "attempt_started", "retry": retry})
        raw = None
        http_status = None
        try:
            raw = self.send(teacher_request(row, self.config.model))
            if isinstance(raw, CapturedResponse):
                http_status, raw = raw.http_status, raw.body
            body_error = response_status(raw)
            http_error = http_status_error(http_status) if http_status is not None else None
            if http_error in {"authentication_failed", "payment_required"}:
                status = http_error
            elif body_error in {"authentication_failed", "payment_required"}:
                status = body_error
            else:
                status = http_error or body_error
            parsed = parse_response(raw) if status is None else {"format_valid": False, "error": status}
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            status = transport_status(exc)
            parsed = {"format_valid": False, "error": status}
        credits = parsed.get("credits")
        if isinstance(credits, dict):
            charged = nonnegative_decimal(credits.get("charged"))
            remaining = nonnegative_decimal(credits.get("remaining"))
            if charged is not None and charged > 0 and remaining == 0:
                status = "provider_credits_exhausted"
        with self.lock:
            if status in {"authentication_failed", "payment_required", "provider_credits_exhausted"} or (
                status and status.startswith("request_rejected_http_")
            ):
                self.stop_reason = self.stop_reason or status
                self.stop.set()
            self.append({
                **base, **parsed,
                "collection_status": "ok" if parsed["format_valid"] else "error",
                "event": "attempt_finished", "retry": retry, "raw_response": raw, "http_status": http_status,
            })
            self.responses["ok" if parsed["format_valid"] else parsed["error"]] += 1
        return status or "finished"

    def collect_group(self, rows: list[dict]) -> None:
        row = rows[0]
        base = self.base_event(row)
        prior = self.fingerprints.get(base["input_fingerprint"])
        if prior is None:
            start_retry = 0
        elif prior.get("error") == "rate_limited":
            start_retry = prior["retry"] + 1
        elif prior.get("error") in {"authentication_failed", "payment_required"}:
            start_retry = 0
        else:
            start_retry = self.config.max_rate_retries + 1
        for retry in range(start_retry, self.config.max_rate_retries + 1):
            if retry and self.stop.wait(self.config.backoff_seconds * 2 ** (retry - 1)):
                break
            if self.attempt(row, base, retry) != "rate_limited":
                break
        with self.lock:
            result = self.fingerprints.get(base["input_fingerprint"])
            if result and result["collection_status"] == "ok":
                original = result.get("deduplicated_from", result["id"])
                for alias in rows:
                    if alias["id"] not in self.latest:
                        self.append({**result, "id": alias["id"], "event": "deduplicated", "deduplicated_from": original})

    def run(self, candidates: list[dict]) -> dict:
        groups = {}
        candidate_ids = set()
        excluded = Counter()
        with ledger_lock(self.ledger):
            previous = read_ledger(self.ledger)
            for event in previous:
                if (event.get("source"), event.get("requested_model"), event.get("policy_version")) != (
                    self.config.source, self.config.model, POLICY_VERSION,
                ):
                    raise ValueError("ledger source, model or policy differs from this run")
                self.latest[event["id"]] = event
                self.fingerprints[event["input_fingerprint"]] = event
            for row in candidates:
                row_id = row["id"]
                if row_id in candidate_ids:
                    raise ValueError("duplicate candidate id")
                candidate_ids.add(row_id)
                if row["policy_version"] != POLICY_VERSION or row.get("source") not in (
                    "codex_synthetic", "gpt_synthetic", "claude_synthetic",
                ):
                    raise ValueError("candidate source or policy differs from the MVP contract")
                disposition = row.get("disposition")
                if disposition in {"clarify", "high_risk"}:
                    excluded[disposition] += 1
                    continue
                if disposition != "classify":
                    raise ValueError("invalid candidate disposition")
                fingerprint = input_fingerprint(row)
                if row_id in self.latest and self.latest[row_id]["input_fingerprint"] != fingerprint:
                    raise ValueError("candidate id has a changed fingerprint, use a new candidate id")
                groups.setdefault(fingerprint, []).append(row)
            selected = list(groups.values())[:self.config.limit]
            with ThreadPoolExecutor(max_workers=self.config.concurrency) as pool:
                list(pool.map(self.collect_group, selected))
            reported_events = read_ledger(self.ledger)
        attempts_total = sum(event["event"] == "attempt_started" for event in reported_events)
        return self.report(len(candidates), len(groups), selected, excluded, attempts_total, reported_events)

    def report(self, total, unique, selected, excluded, attempts_total, events) -> dict:
        states = Counter(
            self.latest.get(row["id"], {}).get("collection_status", "uncollected")
            for group in selected for row in group
        )
        cost = self.config.cost_per_attempt
        token_usage = Counter()
        credits_reported = 0
        charged_responses = 0
        credits_charged = Decimal(0)
        latest_remaining = None
        for event in events:
            if event["event"] != "attempt_finished":
                continue
            raw = event.get("raw_response")
            if not isinstance(raw, dict):
                continue
            data = raw.get("data")
            data = data if isinstance(data, dict) else raw
            usage = data.get("usage", raw.get("usage"))
            if isinstance(usage, dict):
                for key, value in usage.items():
                    if key.endswith("tokens") and type(value) is int and value >= 0:
                        token_usage[key] += value
            credits = data.get("credits", raw.get("credits"))
            if credits is not None:
                credits_reported += 1
            if not isinstance(credits, dict):
                continue
            charged = nonnegative_decimal(credits.get("charged"))
            if charged is not None:
                credits_charged += charged
                charged_responses += 1
            remaining = nonnegative_decimal(credits.get("remaining"))
            if remaining is not None:
                latest_remaining = remaining
        return {
            "source": self.config.source,
            "policy_version": POLICY_VERSION,
            "candidate_count": total,
            "excluded_by_disposition": dict(excluded),
            "unique_classify_inputs": unique,
            "selected_unique_inputs": len(selected),
            "selected_candidate_statuses": dict(states),
            "max_attempts_this_run": self.config.budget,
            "attempts_this_run": self.attempts,
            "live_attempts_this_run": self.attempts if self.config.source == "jev_live" else 0,
            "attempts_in_ledger": attempts_total,
            "attempt_results_this_run": dict(self.responses),
            "stopped_for": self.stop_reason,
            "usage_tokens_in_ledger": dict(token_usage),
            "responses_with_provider_credits_field": credits_reported,
            "responses_with_provider_charged_amount": charged_responses,
            "provider_credits_charged_in_ledger": str(credits_charged) if charged_responses else None,
            "last_reported_provider_credits_remaining": str(latest_remaining) if latest_remaining is not None else None,
            "configured_cost_currency": self.config.cost_currency,
            "estimated_max_cost_this_run": str(cost * self.config.budget) if cost is not None else None,
            "estimated_cost_for_attempts_this_run": str(cost * self.attempts) if cost is not None else None,
        }


def nonnegative_decimal(value: object) -> Decimal | None:
    if type(value) not in (str, int, float):
        return None
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() and amount >= 0 else None


def audit_historical(paths: list[Path]) -> dict:
    """Replay captured legacy intent answers without treating them as MVP labels."""
    report = {}
    for path in paths:
        audit = Counter()
        for row in load_jsonl(path):
            audit["rows"] += 1
            if row.get("error") or not row.get("format_valid"):
                audit["legacy_error_or_invalid"] += 1
                continue
            payload = {"answers": {"intent": row.get("answer")}}
            parsed = parse_response(payload)
            if parsed.get("format_valid") and parsed.get("prediction") == row.get("prediction"):
                audit["matching_predictions"] += 1
            else:
                audit["invalid_or_mismatching_answers"] += 1
        report[path.as_posix()] = dict(audit)
    return {"source": "jev_historical", "files": report, "live_attempts": 0}


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def run_cli(args: argparse.Namespace) -> int:
    if args.command == "audit-historical":
        if args.report.resolve() in {path.resolve() for path in args.input}:
            raise ValueError("historical input and output paths must be distinct")
        report = audit_historical(args.input)
        write_report(args.report, report)
        return int(any(item.get("invalid_or_mismatching_answers") for item in report["files"].values()))
    if len({path.resolve() for path in (args.input, args.ledger, args.report)}) != 3:
        raise ValueError("input, ledger and report must be distinct paths")
    if args.budget < 1 or args.concurrency < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("budget, concurrency and limit must be positive")
    if not 0 <= args.max_rate_retries <= 5 or not 0 <= args.backoff_seconds <= 5 or not 0 < args.timeout <= 300:
        raise ValueError("invalid retry, backoff or timeout bounds")
    if (args.cost_per_attempt is None) != (args.cost_currency is None):
        raise ValueError("provide both cost per attempt and cost currency")
    if args.cost_per_attempt is not None and (not args.cost_per_attempt.is_finite() or args.cost_per_attempt < 0):
        raise ValueError("configured cost per attempt must be finite and nonnegative")
    config = CollectionConfig(
        source=f"jev_{args.mode}", model=args.model, budget=args.budget,
        concurrency=args.concurrency, limit=args.limit, max_rate_retries=args.max_rate_retries,
        backoff_seconds=args.backoff_seconds, cost_per_attempt=args.cost_per_attempt,
        cost_currency=args.cost_currency,
    )
    send = mock_response
    if args.mode == "live":
        if not args.authorize_live:
            raise ValueError("live collection requires explicit budget authorization and --authorize-live")
        secret = os.environ.get(args.api_key_env)
        if not secret:
            raise ValueError(f"missing environment variable {args.api_key_env}")
        if args.transport == "powershell" and not shutil.which("pwsh"):
            raise ValueError("PowerShell 7 is required for the powershell transport")

        def send(payload):
            status, body = request_json(JEV_URL, payload, secret, args.timeout, args.transport, capture_response=True)
            return CapturedResponse.from_wire(status, body, secret)

    report = Collector(config, args.ledger, send).run(load_jsonl(args.input))
    write_report(args.report, report)
    if report["stopped_for"]:
        print(f"teacher collection stopped: {report['stopped_for']}", file=sys.stderr)
        return 2
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    historical = sub.add_parser("audit-historical")
    historical.add_argument("--input", nargs="+", type=Path, required=True)
    historical.add_argument("--report", type=Path, required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--input", type=Path, required=True)
    collect.add_argument("--ledger", type=Path, required=True)
    collect.add_argument("--report", type=Path, required=True)
    collect.add_argument("--mode", choices=("mock", "live"), default="mock")
    collect.add_argument("--budget", type=int, required=True, help="maximum HTTP attempts, including retries")
    collect.add_argument("--limit", type=int, help="first N distinct classify inputs, including previously collected ones")
    collect.add_argument("--concurrency", type=int, default=1)
    collect.add_argument("--max-rate-retries", type=int, default=2)
    collect.add_argument("--backoff-seconds", type=float, default=1.0)
    collect.add_argument("--model", default="jev")
    collect.add_argument("--api-key-env", default="JEVSTATION_API_KEY")
    collect.add_argument("--transport", choices=("urllib", "powershell"),
                         default="powershell" if os.name == "nt" else "urllib")
    collect.add_argument("--timeout", type=float, default=60)
    collect.add_argument("--cost-per-attempt", type=Decimal)
    collect.add_argument("--cost-currency")
    collect.add_argument("--authorize-live", action="store_true")
    return parser.parse_args()


def main() -> int:
    try:
        return run_cli(parse_args())
    except (KeyError, ValueError, OSError, InvalidOperation) as exc:
        print(f"teacher collection failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
