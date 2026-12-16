"""Training-only readers. Reserved records are compared by metadata and digests only."""

import hashlib
import json
from pathlib import Path
import re

from .contract import POLICY_VERSION, SYSTEM_PROMPT, input_fingerprint, render_user
from .training_runtime import sha256
from .validate import compact, duplicate_key

ROOT = Path(__file__).resolve().parent
E1 = ROOT / "data/E1"
TASKS = ROOT / "tasks/generation-v1"
INDEX = ROOT / "configs/p3_exclusions.json"
PINS = {
    "data/E1/manifest.json": "86a5b05802c36533f014bdd2057594784ae04eb7826eac0798d81ea8c1619285",
    "eval/manifest.json": "80cf050d41df162eae70980226b52977a33f69959e8e84d1899bc7b88d6b6dfa",
    "policy.json": "039b500c513aa18ca35f17c85967c1f207fa4359ffa35f8e24e6a3f62c3950a2",
}
INDEX_SHA256 = "81a1a7f6ac34bb7b5536e1c4f1f5dd8f617caa487484f957166d3284a9f51dc8"
MODELS = {"gpt": "GPT-6 (Codex)", "claude": "MiniMax-M3.1-Flash"}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("duplicate JSON key")
        obj[k] = v
    return obj


def _invalid(_):
    raise ValueError("non-finite JSON number")


def strict_json(text):
    obj = json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid)
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object")
    json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf8")
    return obj


def strict_rows(path):
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            try:
                rows.append(strict_json(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    return rows


def normalized_hash(row):
    return digest(json.dumps(duplicate_key(row), ensure_ascii=False, separators=(",", ":")))


def scenario_hash(row):
    return digest(compact(row["scenario"]))


def check_pins():
    for name, expected in PINS.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"manifest or policy digest mismatch: {name}")


def _index():
    check_pins()
    if sha256(INDEX) != INDEX_SHA256:
        raise ValueError("reserved index digest mismatch")
    return strict_json(INDEX.read_text(encoding="utf-8"))


def exclusions():
    return _index()["excluded"]


class Reserved:
    def __init__(self, rows):
        self.ids = {r["id"] for r in rows}
        self.families = {r["family_id"] for r in rows}
        self.fingerprints = {r["input_fingerprint"] for r in rows}
        self.normalized = {r["normalized_sha256"] for r in rows}
        self.scenarios = {r["scenario_sha256"] for r in rows}

    def reject(self, row):
        if row["id"] in self.ids or row["family_id"] in self.families:
            raise ValueError("reserved id or family_id")
        if input_fingerprint(row) in self.fingerprints or normalized_hash(row) in self.normalized:
            raise ValueError("duplicate reserved input")
        if row.get("scenario") and scenario_hash(row) in self.scenarios:
            raise ValueError("reserved scenario")


def train_pool():
    index = _index()
    reserved = Reserved(index["excluded"])
    path = E1 / "train.jsonl"
    manifest = strict_json((E1 / "manifest.json").read_text(encoding="utf-8"))
    if sha256(path) != manifest["outputs"][path.name]["sha256"]:
        raise ValueError("E1 train digest mismatch")
    result = []
    for sft in strict_rows(path):
        messages = sft["messages"]
        payload = strict_json(messages[1]["content"])
        if set(payload) != {"user_input", "history", "context"}:
            raise ValueError("unexpected E1 input fields")
        # Preserve the legacy packet's serialized key order as well as its fingerprint.
        meta = index["train_metadata"][sft["id"]]
        row = {"id": sft["id"], "family_id": sft["family_id"], "user_input": payload["user_input"],
               "history": [{"role": h["role"], "content": h["content"]} for h in payload["history"]],
               "context": payload["context"], "source": "codex_synthetic", "policy_version": POLICY_VERSION,
               **{k: meta[k] for k in ("proposal", "disposition", "scenario", "tags", "generation_batch")}}
        reserved.reject(row)
        if (sft["label_state"] != "teacher_pseudo" or sft["teacher_source"] != "jev_live"
                or sft["policy_version"] != POLICY_VERSION or input_fingerprint(row) != sft["input_fingerprint"]
                or messages[0]["content"] != SYSTEM_PROMPT or messages[1]["content"] != render_user(row)):
            raise ValueError("E1 training evidence mismatch")
        result.append(row)
    if len({r["id"] for r in result}) != 999:
        raise ValueError("E1 training population changed")
    return result


def check_dialogue(row):
    """A truncated assistant opener is valid. The next speaker is always the user."""
    history = row["history"]
    roles = [turn["role"] for turn in history]
    if roles and (roles[-1] != "assistant" or any(a == b for a, b in zip(roles, roles[1:]))):
        raise ValueError("invalid_history_order")
    stage = row["context"].get("stage")
    last = history[-1]["content"] if history else ""
    if stage in ("unregistered", "new") and re.search("已(经)?(预约成功|挂号成功|挂好号)", last):
        raise ValueError("stage_history_conflict")
    if stage == "registered" and re.search("您(还|尚)未挂号", last):
        raise ValueError("stage_history_conflict")
    if row["disposition"] == "classify":
        if set(row.get("tags", ())) & {"clarify", "clarification", "high_risk", "risk_challenge", "escalate"}:
            raise ValueError("challenge_tag")
        if not history and compact(row["user_input"]) in {"那个", "那里", "这个", "就这样", "是的", "嗯", "对", "好"}:
            raise ValueError("unresolved_fragment")
