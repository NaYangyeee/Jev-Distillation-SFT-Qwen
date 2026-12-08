import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from distillation_mvp.contract import LABELS, POLICY_VERSION, input_fingerprint, load_jsonl
from distillation_mvp.dataset import export_sft, freeze_evaluation


def candidate(case_id, family=None, proposal="triage", disposition="classify"):
    return {
        "id": case_id,
        "family_id": family or case_id,
        "user_input": f"合成输入 {case_id}",
        "history": [],
        "context": {},
        "source": "codex_synthetic",
        "policy_version": POLICY_VERSION,
        "proposal": proposal if disposition == "classify" else None,
        "disposition": disposition,
        "scenario": "fixture",
        "tags": [],
    }


def teacher_record(row, prediction="preconsult", **changes):
    return {
        "id": row["id"],
        "input_fingerprint": input_fingerprint(row),
        "policy_version": POLICY_VERSION,
        "source": "jev_live",
        "collection_status": "ok",
        "format_valid": True,
        "prediction": prediction,
        "raw_response": {"data": {"answers": {"intent": {"choice": prediction}}}},
        **changes,
    }


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.eval_rows = [
            candidate(f"eval-{label}-{suffix}", f"eval-{label}", label)
            for label in LABELS
            for suffix in ("a", "b")
        ] + [
            candidate("eval-clarify", "eval-special", disposition="clarify"),
            candidate("eval-risk", "eval-special", disposition="high_risk"),
            candidate("eval-special-family-sibling", "eval-special"),
        ]
        self.candidates = self.write("candidates.jsonl", self.eval_rows)
        self.eval_dir = self.root / "eval"
        self.eval_file = self.eval_dir / "eval.jsonl"
        self.frozen_manifest = freeze_evaluation(self.candidates, self.eval_dir, holdout_per_label=1)

    def write(self, name, rows):
        path = self.root / name
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path

    def export(self, rows, ledger, *, destination="output", **options):
        path = self.root / destination
        manifest = export_sft(
            self.write("expansion.jsonl", rows), self.write("ledger.jsonl", ledger),
            self.eval_file, path, **options
        )
        outputs = {name: load_jsonl(path / name) for name in manifest["outputs"]}
        return manifest, outputs

    def test_freeze_allocates_whole_families_and_guards_content(self):
        rows = load_jsonl(self.eval_file)
        self.assertEqual(len(rows), len(self.eval_rows) - 2)
        self.assertEqual(Counter(row["evaluation_scope"] for row in rows), {"teacher_agreement": 7, "clarify": 1, "high_risk": 1})
        self.assertIn("eval-special-family-sibling", {row["id"] for row in rows})
        self.assertTrue(all(len(row["messages"]) == 2 and "proposal" not in row for row in rows))
        self.assertEqual(
            self.frozen_manifest, freeze_evaluation(self.candidates, self.eval_dir, holdout_per_label=1)
        )
        altered = self.write("altered.jsonl", [*self.eval_rows, candidate("extra")])
        with self.assertRaisesRegex(ValueError, "different package"):
            freeze_evaluation(altered, self.eval_dir, holdout_per_label=1)
        with self.eval_file.open("a", encoding="utf-8") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.export([], [])

    def test_live_labels_follow_prediction_and_preserve_special_cases(self):
        valid = candidate("predict")
        clarified = candidate("ambiguous", disposition="clarify")
        risky = candidate("chain-risk", disposition="high_risk")
        result, outputs = self.export(
            [valid, clarified, risky],
            [
                teacher_record(valid, "info"),
                teacher_record(clarified, "other"),
                teacher_record(risky, "triage"),
            ],
            dev_ratio=0,
        )
        [record] = outputs["train.jsonl"]
        self.assertEqual(record["messages"][-1], {"role": "assistant", "content": "info"})
        self.assertEqual(record["label_state"], "teacher_pseudo")
        self.assertEqual(record["teacher_source"], "jev_live")
        self.assertEqual(set(json.loads(record["messages"][1]["content"])), {"user_input", "history", "context"})
        self.assertEqual(result["generator_proposal_diagnostics"], {"compared": 1, "agree": 0})
        self.assertEqual([row["id"] for row in outputs["clarify.jsonl"]], ["ambiguous"])
        self.assertEqual([row["id"] for row in outputs["high_risk.jsonl"]], ["chain-risk"])
        self.assertTrue(all(len(row["messages"]) == 2
                            for name in ("clarify.jsonl", "high_risk.jsonl") for row in outputs[name]))

    def test_bad_teacher_records_are_quarantined(self):
        changes = {
            "stale": {"input_fingerprint": "stale"},
            "error": {"error": "bad"},
            "status": {"collection_status": "pending"},
            "shape": {"format_valid": "true"},
            "policy": {"policy_version": "old-policy"},
            "unsupported": {"prediction": "clarify"},
            "missing-response": {"raw_response": None},
            "inconsistent-response": {"raw_response": {"answers": {"intent": {"choice": "other"}}}},
            "missing": None,
            "conflict": {},
            "retried": {},
        }
        rows = [candidate(case) for case in changes]
        ledger = [teacher_record(row, **changes[row["id"]]) for row in rows if changes[row["id"]] is not None]
        ledger.append(teacher_record(candidate("conflict"), "other"))
        ledger.insert(0, teacher_record(candidate("retried"), collection_status="error"))
        manifest, outputs = self.export(rows, ledger, dev_ratio=0)
        reasons = {row["id"]: row["reason"] for row in outputs["quarantine.jsonl"]}
        self.assertEqual(reasons["stale"], "teacher_fingerprint_mismatch")
        self.assertEqual(reasons["missing"], "teacher_result_missing")
        self.assertEqual(reasons["conflict"], "conflicting_teacher_predictions")
        for item in ("error", "status", "shape", "policy", "unsupported", "missing-response", "inconsistent-response"):
            self.assertEqual(reasons[item], "teacher_result_invalid")
        self.assertEqual(manifest["outputs"]["quarantine.jsonl"]["rows"], len(changes) - 1)
        self.assertEqual([row["id"] for row in outputs["train.jsonl"]], ["retried"])

    def test_fixture_sources_require_explicit_export_and_keep_provenance(self):
        mock, history = candidate("mock"), candidate("history")
        ledger = [
            teacher_record(mock, source="jev_mock"),
            teacher_record(history, source="jev_historical"),
        ]
        manifest, outputs = self.export([mock, history], ledger, dev_ratio=0)
        self.assertEqual(manifest["teacher_source"], "jev_live")
        self.assertEqual(outputs["train.jsonl"], [])
        for source, case in (("jev_mock", "mock"), ("jev_historical", "history")):
            manifest, outputs = self.export(
                [mock, history], ledger, destination=source, dev_ratio=0, test_source=source
            )
            [record] = outputs["train.jsonl"]
            self.assertEqual(record["id"], case)
            self.assertEqual(record["label_state"], "teacher_fixture")
            self.assertEqual(manifest["teacher_source"], source)

    def test_group_split_blocks_frozen_families_and_renamed_eval_inputs(self):
        copies = [
            candidate("eval-info-new", "eval-info"),
            candidate("new-id", "new-family"),
        ]
        frozen_row = next(row for row in self.eval_rows if row["id"] == "eval-info-a")
        copies[-1]["user_input"] = frozen_row["user_input"]
        changed = {**frozen_row, "user_input": "改过的冻结输入", "family_id": "other"}
        fresh = [
            candidate(f"train-{index}-{suffix}", f"fresh-{index}")
            for index in range(15) for suffix in ("a", "b")
        ]
        rows = [*fresh, *copies, changed]
        ledger = [teacher_record(row) for row in rows]
        manifest, outputs = self.export(rows, ledger, dev_ratio=0.5)
        self.assertEqual(manifest["held_out_classifications"], 2)
        self.assertEqual([row["reason"] for row in outputs["quarantine.jsonl"]], ["frozen_input_changed"])
        train_groups = {row["family_id"] for row in outputs["train.jsonl"]}
        dev_groups = {row["family_id"] for row in outputs["dev.jsonl"]}
        self.assertTrue(train_groups and dev_groups)
        self.assertFalse(train_groups & dev_groups)
        self.assertEqual(train_groups | dev_groups, {row["family_id"] for row in fresh})

    def test_duplicate_and_invalid_candidates_are_isolated(self):
        bad = candidate("malformed")
        bad["history"] = [{"role": "system", "content": "invalid role"}]
        duplicate = [candidate("duplicate", "left"), candidate("duplicate", "right")]
        same_input = [candidate("repeat-a"), candidate("repeat-b")]
        same_input[-1]["user_input"] = same_input[0]["user_input"]
        stale = {**candidate("bad-fingerprint"), "input_fingerprint": "old"}
        good = candidate("valid")
        records = [bad, *duplicate, *same_input, stale, good]
        manifest, outputs = self.export(records, [teacher_record(good)], dev_ratio=0)
        self.assertEqual(manifest["quarantine_reasons"], {
            "invalid_candidate": 1,
            "duplicate_candidate_id": 2,
            "duplicate_candidate_input": 2,
            "candidate_fingerprint_mismatch": 1,
        })
        self.assertEqual([row["id"] for row in outputs["train.jsonl"]], ["valid"])


if __name__ == "__main__":
    unittest.main()
