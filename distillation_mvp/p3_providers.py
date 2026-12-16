"""Project 03 blind teachers. No live requests without an explicit caller opt-in."""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request

from .contract import LABELS, POLICY_VERSION, input_fingerprint, load_jsonl, render_user
from .dataset import valid_teacher_prediction
from .teacher import (
    CapturedResponse, http_status_error, ledger_lock, parse_response, read_ledger, teacher_request,
    transport_status,
)
from .validate import DIRECT_ID, LABEL_TEXT, STAGES

_KEYS = {"gpt": "OPENAI_API_KEY", "claude": "ANTHROPIC_API_KEY"}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def blind_request(row):
    """Whitelist the same state and frozen criteria as teacher_request, including nested keys."""
    if row.get("policy_version") != POLICY_VERSION or row.get("disposition") != "classify":
        raise ValueError("expected a four-class candidate under the current policy")
    if any(tag in ("risk_challenge", "high_risk", "clarify") for tag in row.get("tags", [])):
        raise ValueError("challenge tag in classification candidate")
    history, context = row.get("history"), row.get("context")
    if not isinstance(history, list) or len(history) > 12 or any(
        not isinstance(turn, dict) or set(turn) != {"role", "content"}
        or turn["role"] not in ("assistant", "user") for turn in history
    ):
        raise ValueError("invalid history")
    if not isinstance(context, dict) or set(context) - {"stage"} or (
        "stage" in context and (not _text(context["stage"]) or context["stage"] not in STAGES)
    ):
        raise ValueError("invalid context")
    for value in [row.get("user_input"), *(turn["content"] for turn in history)]:
        if not _text(value) or len(value) > 1500 or LABEL_TEXT.search(value) or DIRECT_ID.search(value):
            raise ValueError("invalid or unblinded input")
    request = teacher_request(row, "jev")
    question = request["questions"]["intent"]
    return {"instructions": question["instructions"], "criteria": dict(question["criteria"]),
            "state": request["state"]}


def _candidates(rows):
    indexed = {}
    for row in rows:
        if row.get("disposition") in ("clarify", "high_risk"):
            continue
        blind_request(row)
        key = row.get("id")
        if not _text(key) or key in indexed:
            raise ValueError("missing or duplicate sample_id")
        fp = input_fingerprint(row)
        if row.get("input_fingerprint", fp) != fp:
            raise ValueError("candidate fingerprint mismatch")
        indexed[key] = fp
    return indexed


def _base(key, fp, provider, model, source):
    return {
        "sample_id": key, "input_fingerprint": fp, "policy_version": POLICY_VERSION,
        "provider": provider, "requested_model": model, "model_version": model,
        "prediction": None, "raw_response": None, "format_valid": False,
        "error": None, "usage": None, "source": source,
    }


def _jev_record(event, fp):
    raw = event.get("raw_response")
    parsed = parse_response(raw)
    model = event.get("requested_model")
    version = event.get("teacher_model")
    item = {
        **_base(event["id"], event.get("input_fingerprint"), "jev", model, "live"),
        "policy_version": event.get("policy_version"), "model_version": version,
        "http_status": event.get("http_status"), "usage": parsed.get("usage"),
        "raw_response": raw, "ledger_source": event.get("source"),
    }
    if event.get("input_fingerprint") != fp:
        item["error"] = "fingerprint_mismatch"
    elif event.get("source") != "jev_live":
        item.update(error="non_live_jev", source="fixture")
    elif event.get("event") == "attempt_started":
        item["error"] = "attempt_pending"
    elif (
        event.get("event") not in ("attempt_finished", "deduplicated")
        or not valid_teacher_prediction(event, source="jev_live")
        or event.get("error") is not None
        or not _text(model) or not model.startswith("jev")
        or not _text(version) or not version.startswith("jev")
        or parsed.get("teacher_model") != version
        or not _successful(item["http_status"]) or raw.get("code", 0) != 0 or raw.get("error")
    ):
        item["error"] = event.get("error") or "invalid_jev_result"
    else:
        item.update(prediction=parsed["prediction"], format_valid=True)
    return item


def _successful(status):
    return type(status) is int and 200 <= status < 300


def from_jev(rows, ledger_path):
    """Read the original ledger without lock creation, truncation or other writes."""
    indexed = _candidates(rows)
    by_id = defaultdict(list)
    for event in load_jsonl(ledger_path):
        key = event.get("id")
        if key in indexed:
            by_id[key].append(_jev_record(event, indexed[key]))
    output = []
    for key in indexed:
        attempts = by_id[key]
        if not attempts:
            continue  # The consensus join detects missing results.
        good = [item for item in attempts if item["format_valid"]]
        conflicts = {(item["model_version"], item["prediction"]) for item in good}
        drift = next((r for r in attempts if r["error"] == "fingerprint_mismatch"), None)
        if drift:
            output.append(drift)
        elif len(conflicts) > 1:
            output.append({**good[-1], "error": "conflicting_jev_results", "format_valid": False,
                           "prediction": None, "conflicting_results": good})
        else:
            output.append((good or attempts)[-1])
    return output


def _answer(provider, raw):
    """Extract only a complete single answer. Reject truncation, tools and refusals."""
    if not isinstance(raw, dict) or raw.get("error"):
        return None
    if provider == "jev":
        if raw.get("code", 0) == 0:
            return parse_response(raw).get("prediction")
    if provider == "gpt":
        choices = raw.get("choices")
        if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict):
            choice = choices[0]
            message = choice.get("message")
            if choice.get("finish_reason") == "stop" and isinstance(message, dict) and not (
                message.get("refusal") or message.get("tool_calls")
            ):
                return message.get("content")
    if provider == "claude":
        blocks = raw.get("content")
        if (raw.get("stop_reason") == "end_turn" and isinstance(blocks, list) and len(blocks) == 1
                and isinstance(blocks[0], dict) and blocks[0].get("type") == "text"):
            return blocks[0].get("text")
    return None


def validate_record(record):
    """Re-parse the saved response. The caller must also bind ID, policy and fingerprint to its row."""
    if not isinstance(record, dict):
        return False
    provider = record.get("provider")
    source = record.get("source")
    raw = record.get("raw_response")
    model = record.get("requested_model")
    version = record.get("model_version")
    if (
        provider not in ("jev", "gpt", "claude")
        or source not in ("live", "manual_import", "fixture")
        or not all(_text(v) for v in (record.get("sample_id"), model, version))
        or not re.fullmatch(r"[a-f0-9]{64}", str(record.get("input_fingerprint")))
        or record.get("policy_version") != POLICY_VERSION or record.get("format_valid") is not True
        or "error" not in record or record["error"] is not None or "usage" not in record
        or record.get("prediction") not in LABELS
    ):
        return False
    if source == "fixture" and isinstance(raw, str):
        return raw.strip() == record["prediction"]
    if provider != "jev" and version != model:
        return False
    if source == "manual_import":
        return provider in _KEYS and isinstance(raw, str) and raw.strip() == record["prediction"]
    if not _successful(record.get("http_status")) or not isinstance(raw, dict):
        return False
    if provider == "jev":
        if (record.get("ledger_source") != "jev_live" or not model.startswith("jev")
                or not version.startswith("jev") or parse_response(raw).get("teacher_model") != version):
            return False
    elif raw.get("model") != version:
        return False
    answer = _answer(provider, raw)
    return isinstance(answer, str) and answer.strip() == record["prediction"]


def _payload(row, provider, model):
    prompt = blind_request(row)
    system = "\n".join([
        prompt["instructions"], json.dumps(prompt["criteria"], ensure_ascii=False),
        "只返回一个标签，不要解释或添加标点。",
    ])
    user = {"role": "user", "content": render_user(row)}
    if provider == "gpt":
        return {"model": model, "max_completion_tokens": 256, "messages": [
            {"role": "system", "content": system}, user,
        ]}
    return {"model": model, "max_tokens": 256, "system": system, "messages": [user]}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _post(provider, payload, secret, timeout):
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if provider == "gpt":
        url = "https://api.openai.com/v1/chat/completions"
        headers["Authorization"] = "Bearer " + secret
    else:
        url = "https://api.anthropic.com/v1/messages"
        headers.update({"x-api-key": secret, "anthropic-version": "2023-06-01"})
    request = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode(), headers=headers)
    try:
        response = urllib.request.build_opener(_NoRedirect()).open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        body = response.read().decode("utf-8-sig", errors="replace")
        return CapturedResponse.from_wire(response.status, body, secret)


def _finish(item, raw, answer, error=None):
    label = answer.strip() if isinstance(answer, str) else None
    if not error and label not in LABELS:
        error = "invalid_output"
    return {**item, "raw_response": raw, "prediction": None if error else label,
            "format_valid": not error, "error": error}


def _request(item, send, payload):
    try:
        reply = send(payload)
    except TimeoutError:
        return {**item, "error": "timeout"}
    except (OSError, ValueError, RuntimeError) as exc:
        return {**item, "error": transport_status(exc)}
    if not isinstance(reply, CapturedResponse):
        reply = CapturedResponse(200, reply)
    raw = reply.body
    version = raw.get("model") if isinstance(raw, dict) else None
    usage = raw.get("usage") if isinstance(raw, dict) else None
    error = http_status_error(reply.http_status)
    if not error and version != item["requested_model"]:
        error = "model_version_mismatch"
    updated = {**item, "http_status": reply.http_status, "usage": usage,
               "model_version": version or item["requested_model"]}
    return _finish(updated, raw, _answer(item["provider"], raw), error)


_CACHE = "p3-teacher-v1"


class _Cache:
    """One append-only ledger per provider, pinned model and policy. Call under ledger_lock."""

    def __init__(self, path, provider, model):
        if provider not in _KEYS or not _text(model) or model.strip() != model:
            raise ValueError("expected gpt or claude and an exact model version")
        if model.lower().startswith("claude" if provider == "gpt" else "gpt"):
            raise ValueError("model and provider disagree")
        self.path = path
        self.provider, self.model = provider, model
        self.attempts = 0
        self.latest = {}
        self.by_fp = {}
        self.fixture = None
        if path.exists() and path.stat().st_size:
            # Only repair a torn final append on a known Project 03 ledger.
            with path.open("rb") as handle:
                first = json.loads(handle.readline())
            if first.get("schema") != _CACHE:
                raise ValueError("not a Project 03 teacher cache")
            for event in read_ledger(path):
                self._index(event)

    def _index(self, event):
        item = event["record"]
        kind = event["event"]
        if (
            event["schema"] != _CACHE or kind not in ("start", "finish", "import")
            or item["provider"] != self.provider or item["requested_model"] != self.model
            or item["policy_version"] != POLICY_VERSION
            or item["source"] not in ("fixture", "live", "manual_import")
            or (item["source"] == "manual_import") != (kind == "import")
            or (item["format_valid"] is True and not validate_record(item))
        ):
            raise ValueError("invalid cache record or different provider, model or policy")
        fixture = item["source"] == "fixture"
        if self.fixture is not None and self.fixture != fixture:
            raise ValueError("fixture cache must be separate")
        self.fixture = fixture
        if kind == "start":
            self.attempts += 1
        key, fp = item["sample_id"], item["input_fingerprint"]
        prior = self.latest.get(key)
        if prior and prior["format_valid"]:
            raise ValueError("cannot replace a valid result")
        self.latest[key] = item
        if item["error"] != "fingerprint_mismatch":
            self.by_fp[fp] = item

    def append(self, kind, item):
        event = {"schema": _CACHE, "event": kind, "record": item}
        line = json.dumps(event, ensure_ascii=False, allow_nan=False)
        self._index(event)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def lookup(self, key, fp):
        item = self.latest.get(key)
        if item and item["input_fingerprint"] != fp:
            return {**item, "format_valid": False, "error": "fingerprint_mismatch", "prediction": None}
        matched = self.by_fp.get(fp)
        if matched and matched["sample_id"] != key and (not item or matched["format_valid"]):
            return {**matched, "sample_id": key, "deduplicated_from": matched["sample_id"]}
        return item

    def results(self, indexed):
        return [record for key, fp in indexed.items() if (record := self.lookup(key, fp))]


def read_cache(rows, provider, model, cache_path):
    path = Path(cache_path)
    indexed = _candidates(rows)
    with ledger_lock(path):
        return _Cache(path, provider, model).results(indexed)


def _manual_record(data, indexed, provider, model):
    key = data.get("sample_id")
    if not _text(key) or key not in indexed:
        raise ValueError("unknown sample_id in import")
    if (
        data.get("provider") != provider or data.get("model_version") != model
        or data.get("policy_version") != POLICY_VERSION
        or data.get("source", "manual_import") != "manual_import"
    ):
        raise ValueError("import provider, model, source or policy mismatch")
    fp = data.get("input_fingerprint")
    raw = data.get("raw_response")
    item = _base(key, fp, provider, model, "manual_import")
    item["usage"] = data.get("usage")
    error = None
    if fp != indexed[key]:
        error = "fingerprint_mismatch"
    elif data.get("error") is not None or data.get("format_valid", True) is not True:
        error = "reported_failure"
    elif "prediction" in data and (not isinstance(raw, str) or data["prediction"] != raw.strip()):
        error = "prediction_mismatch"
    return _finish(item, raw, raw, error)


def import_results(rows, path, provider, model, cache_path):
    """Import complete or partial shards. Re-importing an identical response is a no-op."""
    path, cache_path = Path(path), Path(cache_path)
    if path.resolve() == cache_path.resolve():
        raise ValueError("import and cache paths must differ")
    indexed = _candidates(rows)
    incoming = [_manual_record(r, indexed, provider, model) for r in load_jsonl(path)]
    with ledger_lock(cache_path):
        cache = _Cache(cache_path, provider, model)
        if cache.fixture:
            raise ValueError("cannot import into fixture cache")
        planned = {}
        for item in incoming:
            key = item["sample_id"]
            prior = planned.get(key) or cache.lookup(key, indexed[key])
            if prior == item:
                continue
            if key in planned or prior and (
                prior["format_valid"] or cache.latest.get(key, {}).get("format_valid")
            ):
                raise ValueError(f"conflicting import for {key}")
            planned[key] = item
        for item in planned.values():
            cache.append("import", item)
        return cache.results(indexed)


def collect(rows, provider, model, cache_path, *, budget, authorize_live=False, timeout=60,
            retry_failed=False, send=None):
    """Budget counts started calls across restarts. A supplied sender is always a fixture."""
    if type(budget) is not int or budget < 1 or not 0 < timeout <= 300:
        raise ValueError("positive attempt budget and timeout <= 300 required")
    rows = list(rows)
    indexed = _candidates(rows)
    path = Path(cache_path)
    fixture = send is not None
    with ledger_lock(path):
        cache = _Cache(path, provider, model)
        if cache.fixture is not None and cache.fixture != fixture:
            raise ValueError("fixture cache must be separate")
        if not fixture:
            if authorize_live is not True:
                raise ValueError("explicit live authorization required")
            secret = os.environ.get(_KEYS[provider], "").strip()
            if not secret:
                raise ValueError(f"missing {_KEYS[provider]}")

            def send(payload):
                return _post(provider, payload, secret, timeout)

        seen = set()
        for row in rows:
            key = row["id"]
            if key not in indexed or indexed[key] in seen:
                continue
            fp = indexed[key]
            seen.add(fp)
            prior = cache.lookup(key, fp)
            if prior and (prior["format_valid"] or prior["error"] == "fingerprint_mismatch" or not retry_failed):
                continue
            if cache.attempts >= budget:
                break
            item = _base(key, fp, provider, model, "fixture" if fixture else "live")
            payload = _payload(row, provider, model)
            cache.append("start", {**item, "error": "attempt_pending"})
            result = _request(item, send, payload)
            cache.append("finish", result)
            if not result["format_valid"]:
                break  # Do not spend further budget on a failing transport, model or contract.
        return cache.results(indexed)
