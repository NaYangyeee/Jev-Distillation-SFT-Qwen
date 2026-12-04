"""Local annotation data and the bridge to the CARE research packet."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
import re
import secrets
import sqlite3
import sys
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "实验准备"
PREP_DEPS = ROOT / ".venv" / "prep-deps"
sys.path.insert(0, str(RESEARCH))
try:
    import care_contract as care
except ModuleNotFoundError:
    if not PREP_DEPS.is_dir():
        raise
    sys.path.append(str(PREP_DEPS))
    import care_contract as care

from jsonschema import ValidationError


POLICY = care.SCHEMA["properties"]["policy_version"]["const"]
BRIEFING_PATH = RESEARCH / "handover" / "SECOND_ANNOTATOR_BRIEFING_ZH.md"
BUILTIN_PATH = RESEARCH / "handover" / "annotation_you.v1.jsonl"
LABELS = care.LABELS
PACKET_KEYS = {"record_id", "policy_version", "family_id", "inputs", "input_hash", "annotation", "comment"}
DECISION_KEYS = {"primary_intent", "secondary_intents", "acceptable_intents", "policy_action", "evidence", "comment"}

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY, ordinal INTEGER NOT NULL UNIQUE, count INTEGER NOT NULL,
    duplicates INTEGER NOT NULL, builtin INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS samples (
    dataset TEXT NOT NULL REFERENCES datasets(id), position INTEGER NOT NULL,
    record_id TEXT NOT NULL, packet TEXT NOT NULL, partition_name TEXT NOT NULL,
    PRIMARY KEY (dataset, position), UNIQUE (dataset, record_id)
);
CREATE TABLE IF NOT EXISTS annotators (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, salt BLOB NOT NULL, verifier BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY, dataset TEXT NOT NULL REFERENCES datasets(id),
    annotator TEXT NOT NULL REFERENCES annotators(id)
);
CREATE TABLE IF NOT EXISTS progress (
    dataset TEXT NOT NULL REFERENCES datasets(id), annotator TEXT NOT NULL REFERENCES annotators(id),
    position INTEGER NOT NULL, PRIMARY KEY (dataset, annotator)
);
CREATE TABLE IF NOT EXISTS annotations (
    dataset TEXT NOT NULL, position INTEGER NOT NULL, annotator TEXT NOT NULL REFERENCES annotators(id),
    revision INTEGER NOT NULL, status TEXT NOT NULL CHECK (status IN ('completed', 'review')),
    decision TEXT NOT NULL, guide_version TEXT NOT NULL, saved_at TEXT NOT NULL,
    PRIMARY KEY (dataset, annotator, position),
    FOREIGN KEY (dataset, position) REFERENCES samples(dataset, position)
);
CREATE TABLE IF NOT EXISTS revisions (
    dataset TEXT NOT NULL, position INTEGER NOT NULL, annotator TEXT NOT NULL,
    revision INTEGER NOT NULL, status TEXT NOT NULL, decision TEXT NOT NULL,
    guide_version TEXT NOT NULL, saved_at TEXT NOT NULL,
    PRIMARY KEY (dataset, annotator, position, revision),
    FOREIGN KEY (dataset, annotator, position) REFERENCES annotations(dataset, annotator, position)
);
"""


class RequestError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(content):
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def blank_annotation(annotator=None):
    return {
        "primary_intent": None,
        "secondary_intents": [],
        "acceptable_intents": [],
        "needs_clarification": None,
        "policy_action": None,
        "risk_trigger": None,
        "risk_review_status": "not_assessed",
        "review_status": "pending",
        "annotators": [annotator] if annotator else [],
        "evidence": [],
    }


def validate_packet_annotation(packet, annotation):
    care.validate_record({
        "record_id": packet["record_id"],
        "policy_version": packet["policy_version"],
        "partition": "unassigned",
        "grouping": dict.fromkeys(care.SCHEMA["properties"]["grouping"]["required"])
        | {"family_id": packet["family_id"]},
        "source": {
            "kind": "assistant_synthetic", "rights_status": "synthetic_no_patient_source",
            "external_transfer_authorized": False,
        },
        "inputs": packet["inputs"],
        "annotation": annotation,
        "teacher_outputs": [],
        "provenance": {},
    })


def unique_properties(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("重复 JSON 字段")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"JSON 不支持 {value}")


def parse_json(content):
    return json.loads(content, object_pairs_hook=unique_properties, parse_constant=reject_constant)


def parse_dataset(name, content):
    if not isinstance(content, str) or not content.strip():
        raise RequestError("文件没有可导入的样本。")
    if not isinstance(name, str) or not name.lower().endswith((".json", ".jsonl")):
        raise RequestError("请选择 UTF-8 编码的 JSON 或 JSONL 文件。")
    content = content.removeprefix("\ufeff")
    try:
        if name.lower().endswith(".jsonl"):
            records = [parse_json(line) for line in content.split("\n") if line.strip()]
        else:
            value = parse_json(content)
            records = value if isinstance(value, list) else [value]
    except (ValueError, RecursionError) as error:
        raise RequestError("文件中的 JSON 格式有误，请检查语法或文件扩展名。") from error
    if not records:
        raise RequestError("文件没有可导入的样本。")

    packets, seen, input_hashes = [], set(), set()
    for index, row in enumerate(records, 1):
        try:
            if not isinstance(row, dict):
                raise ValueError("expected object")
            if set(row) == PACKET_KEYS:
                packet = {key: row[key] for key in PACKET_KEYS - {"annotation", "comment"}}
                if not isinstance(row["comment"], str):
                    raise ValueError("expected comment string")
                validate_packet_annotation(packet, row["annotation"])
                partition = "unknown"
            else:
                care.validate_record(row)
                packet = {key: row[key] for key in ("record_id", "policy_version", "inputs")}
                packet["family_id"] = row["grouping"]["family_id"]
                packet["input_hash"] = care.hash_inputs(row["inputs"])
                partition = row["partition"]
            if row["annotation"]["review_status"] != "pending":
                raise RequestError(f"第 {index} 条已进入审核数据，请使用待标注批次。")
            if packet["input_hash"] != care.hash_inputs(packet["inputs"]):
                raise RequestError(f"第 {index} 条输入校验值与原文不匹配。")
            dumps(packet).encode("utf-8")
        except (ValidationError, ValueError, KeyError, TypeError, IndexError, RecursionError) as error:
            if isinstance(error, RequestError):
                raise
            raise RequestError(f"第 {index} 条不符合 {POLICY} 候选或标注包格式。") from error
        if packet["record_id"] in seen:
            raise RequestError(f"第 {index} 条样本 ID 重复，整批未导入。")
        seen.add(packet["record_id"])
        input_hashes.add(packet["input_hash"])
        packets.append((packet, partition))
    return packets, len(packets) - len(input_hashes)


def normalize_decision(packet, status, decision, annotator):
    if status not in ("completed", "review") or not isinstance(decision, dict) or set(decision) != DECISION_KEYS:
        raise RequestError("标注字段缺失或格式有误。")
    comment = decision["comment"]
    if not isinstance(comment, str) or len(comment) > 4000:
        raise RequestError("备注最多 4000 字。")
    if status == "review" and not comment.strip():
        raise RequestError("请填写待复核原因。")
    action = decision["policy_action"]
    if action not in ("ROUTE", "CLARIFY", "ESCALATE", None):
        raise RequestError("请选择协议内的动作。")
    if status == "completed" and (action is None or action == "ESCALATE"):
        raise RequestError("请完成意图判断，升级疑问请提交待复核。")
    annotation = blank_annotation(annotator)
    for key in DECISION_KEYS - {"comment"}:
        annotation[key] = decision[key]
    annotation["needs_clarification"] = None if action is None else action == "CLARIFY"
    evidence = decision["evidence"]
    try:
        # The project validator verifies the actual text. Restrict its history syntax
        # to nonnegative indices so alternate spellings cannot address another turn.
        validate_packet_annotation(packet, annotation)
        for span in evidence:
            field = span["field"]
            if not re.fullmatch(r"user_input|history\.[0-3]\.content", field):
                raise ValueError("invalid span")
            inputs = packet["inputs"]
            text = (inputs["user_input"] if field == "user_input"
                    else inputs["history"][int(field.split(".")[1])]["content"])
            if span["end"] > len(text):
                raise ValueError("span outside source")
        dumps(decision).encode("utf-8")
    except (ValidationError, ValueError, TypeError, IndexError, KeyError) as error:
        raise RequestError("标注不符合协议。请检查意图、动作和证据是否对应原文。") from error
    return annotation


def describe_dataset(row):
    label = "当前标注任务" if row["builtin"] else f"导入批次 {row['ordinal']:02d}"
    return {"id": row["id"], "count": row["count"], "label": label, "duplicates": row["duplicates"]}


class Store:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        briefing = BRIEFING_PATH.read_text(encoding="utf-8-sig")
        # The handover instructions mention a file path. The web UI handles the
        # handoff itself, so use generic packet wording in the blind guide.
        self.briefing = briefing.replace("`annotation_you.v1.jsonl`", "标注包")
        self.guide_version = f"{POLICY}/blind-{digest(briefing)[:12]}"
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def import_dataset(self, name, content, builtin=False):
        samples, duplicates = parse_dataset(name, content)
        # Fingerprint the scientific inputs and scope, ignoring filenames,
        # source answers and order, while retaining the first import order.
        fingerprint = sorted(
            (packet["record_id"], packet["policy_version"], packet["family_id"], packet["input_hash"], partition)
            for packet, partition in samples
        )
        dataset = digest(dumps(fingerprint))
        with self.connect(write=True) as db:
            row = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset,)).fetchone()
            existing = row is not None
            if not existing:
                ordinal = db.execute("SELECT COALESCE(MAX(ordinal), 0) + 1 FROM datasets").fetchone()[0]
                db.execute("INSERT INTO datasets VALUES (?, ?, ?, ?, ?)",
                           (dataset, ordinal, len(samples), duplicates, builtin))
                db.executemany(
                    "INSERT INTO samples VALUES (?, ?, ?, ?, ?)",
                    ((dataset, i, packet["record_id"], dumps(packet), partition)
                     for i, (packet, partition) in enumerate(samples)),
                )
            if builtin:
                db.execute("UPDATE datasets SET builtin = (id = ?) WHERE builtin = 1 OR id = ?",
                           (dataset, dataset))
            row = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset,)).fetchone()
        return describe_dataset(row) | {"existing": existing}

    def catalogs(self):
        with self.connect() as db:
            rows = db.execute("SELECT * FROM datasets ORDER BY builtin DESC, ordinal")
            return [describe_dataset(row) for row in rows]

    @staticmethod
    def _key(passphrase, salt):
        return hashlib.scrypt(passphrase.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)

    def start_session(self, dataset, annotator, passphrase):
        if not isinstance(dataset, str) or not isinstance(annotator, str) or not isinstance(passphrase, str):
            raise RequestError("请填写任务、标注者代号和口令。")
        annotator = unicodedata.normalize("NFKC", annotator).strip()
        if not re.fullmatch(r"[\w.\-]{1,40}", annotator) or annotator in (".", ".."):
            raise RequestError("代号使用 1–40 个字母、数字、汉字、点、连字符或下划线。")
        if annotator.casefold().startswith(("agent-as-", "scripted_role_")):
            raise RequestError("该标注者代号为实验脚本保留。")
        if not 8 <= len(passphrase) <= 128:
            raise RequestError("口令须为 8–128 个字符。")
        key = annotator.casefold()
        name_salt = secrets.token_bytes(16)
        token = secrets.token_urlsafe(32)
        with self.connect(write=True) as db:
            self._dataset(db, dataset)
            account = db.execute("SELECT * FROM annotators WHERE id = ?", (key,)).fetchone()
            if account is None:
                db.execute("INSERT INTO annotators VALUES (?, ?, ?, ?)",
                           (key, annotator, name_salt, self._key(passphrase, name_salt)))
            elif not hmac.compare_digest(account["verifier"], self._key(passphrase, account["salt"])):
                raise RequestError("标注者代号或口令有误。", 401)
            db.execute("INSERT INTO sessions VALUES (?, ?, ?)", (digest(token), dataset, key))
            return self._progress(db, dataset, key) | {"token": token}

    @staticmethod
    def _dataset(db, dataset):
        row = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset,)).fetchone()
        if row is None:
            raise RequestError("找不到此任务。", 404)
        return row

    @staticmethod
    def _session(db, token):
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            raise RequestError("请先登录标注任务。", 401)
        row = db.execute(
            "SELECT dataset, annotator, name FROM sessions JOIN annotators ON annotator = id WHERE token_hash = ?",
            (digest(token),),
        ).fetchone()
        if row is None:
            raise RequestError("会话已失效，请重新登录。", 401)
        return row

    def _progress(self, db, dataset, annotator):
        count = self._dataset(db, dataset)["count"]
        row = db.execute("SELECT position FROM progress WHERE dataset = ? AND annotator = ?",
                         (dataset, annotator)).fetchone()
        counts = dict(db.execute(
            "SELECT status, count(*) FROM annotations WHERE dataset = ? AND annotator = ? GROUP BY status",
            (dataset, annotator),
        ))
        return {"position": row["position"] if row else 0, "count": count,
                "done": counts.get("completed", 0), "review": counts.get("review", 0)}

    @staticmethod
    def _set_position(db, dataset, annotator, index):
        db.execute(
            "INSERT INTO progress VALUES (?, ?, ?) ON CONFLICT(dataset, annotator) "
            "DO UPDATE SET position = excluded.position",
            (dataset, annotator, index),
        )

    def _item(self, db, dataset, annotator, index=None):
        progress = self._progress(db, dataset, annotator)
        if index is None:
            index = progress["position"]
        if not 0 <= index < progress["count"]:
            raise RequestError("样本位置超出任务范围。", 404)
        row = db.execute("SELECT packet FROM samples WHERE dataset = ? AND position = ?",
                         (dataset, index)).fetchone()
        saved = db.execute(
            "SELECT revision, status, decision FROM annotations WHERE dataset = ? AND annotator = ? AND position = ?",
            (dataset, annotator, index),
        ).fetchone()
        if saved:
            saved = dict(saved) | {"decision": json.loads(saved["decision"])}
        return progress | {
            "index": index,
            "item": {"display_id": f"#{index + 1:04d}", "inputs": json.loads(row["packet"])["inputs"]},
            "saved": saved,
        }

    def get_item(self, token, index=None):
        with self.connect(write=index is not None) as db:
            session = self._session(db, token)
            dataset, annotator = session["dataset"], session["annotator"]
            view = self._item(db, dataset, annotator, index)
            if index is not None:
                self._set_position(db, dataset, annotator, index)
                view["position"] = index
            return view

    def logout(self, token):
        with self.connect(write=True) as db:
            self._session(db, token)
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (digest(token),))

    def save(self, token, index, revision, status, decision):
        if type(index) is not int or type(revision) is not int or revision < 0:
            raise RequestError("样本位置或标注版本不正确。")
        with self.connect(write=True) as db:
            session = self._session(db, token)
            dataset, annotator = session["dataset"], session["annotator"]
            sample = db.execute("SELECT packet FROM samples WHERE dataset = ? AND position = ?",
                                (dataset, index)).fetchone()
            if sample is None:
                raise RequestError("样本位置超出任务范围。", 404)
            annotation = normalize_decision(json.loads(sample["packet"]), status, decision, session["name"])
            normalized = {key: annotation[key] for key in DECISION_KEYS - {"comment"}}
            normalized["comment"] = decision["comment"]
            decision_json = dumps(normalized)
            current = db.execute(
                "SELECT * FROM annotations WHERE dataset = ? AND annotator = ? AND position = ?",
                (dataset, annotator, index),
            ).fetchone()
            if not (current and current["decision"] == decision_json and current["status"] == status):
                actual_revision = current["revision"] if current else 0
                if revision != actual_revision:
                    raise RequestError("此条已在其他页面更新。请保留你的备注，重新载入此条后再编辑。", 409)
                values = (dataset, index, annotator, actual_revision + 1, status, decision_json,
                          self.guide_version, datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
                db.execute(
                    "INSERT INTO annotations VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(dataset, annotator, position) DO UPDATE SET revision = excluded.revision, "
                    "status = excluded.status, decision = excluded.decision, guide_version = excluded.guide_version, "
                    "saved_at = excluded.saved_at",
                    values,
                )
                db.execute("INSERT INTO revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", values)
            count = self._dataset(db, dataset)["count"]
            next_index = min(index + 1, count - 1)
            self._set_position(db, dataset, annotator, next_index)
            return self._item(db, dataset, annotator, next_index)

    def export(self, token, review=False):
        with self.connect() as db:
            session = self._session(db, token)
            dataset, annotator, name = session["dataset"], session["annotator"], session["name"]
            rows = db.execute(
                "SELECT a.*, s.packet, s.partition_name FROM annotations a JOIN samples s USING(dataset, position) "
                "WHERE a.dataset = ? AND annotator = ? AND status = ? ORDER BY a.position",
                (dataset, annotator, "review" if review else "completed"),
            )
            packets = []
            for row in rows:
                packet = json.loads(row["packet"])
                decision = json.loads(row["decision"])
                candidate = normalize_decision(packet, row["status"], decision, name)
                annotation = blank_annotation(name) if review else candidate
                validate_packet_annotation(packet, annotation)
                source = {"mode": "blind", "status": row["status"], "dataset_version": dataset,
                          "guide_version": row["guide_version"], "annotator": name, "saved_at": row["saved_at"],
                          "revision": row["revision"], "input_partition": row["partition_name"]}
                if review:
                    source["proposed_annotation"] = candidate
                packets.append(packet | {"annotation": annotation, "comment": decision["comment"],
                                         "annotation_platform": source})
        return "".join(dumps(packet) + "\n" for packet in packets)
