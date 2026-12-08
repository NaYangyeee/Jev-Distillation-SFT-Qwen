"""Shared input contract for offline distillation; standard library only."""

import hashlib
import json
from pathlib import Path


POLICY = json.loads(Path(__file__).with_name("policy.json").read_text(encoding="utf-8"))
POLICY_VERSION = POLICY["version"]
LABELS = tuple(POLICY["labels"])
SYSTEM_PROMPT = POLICY["system_prompt"]


def input_payload(row):
    return {key: row[key] for key in ("user_input", "history", "context")}


def render_user(row):
    return json.dumps(input_payload(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def input_fingerprint(row):
    bound_input = f"{row['policy_version']}\n{render_user(row)}"
    return hashlib.sha256(bound_input.encode("utf-8")).hexdigest()


def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number}: {error.msg}") from error
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: expected a JSON object")
                rows.append(row)
    return rows
