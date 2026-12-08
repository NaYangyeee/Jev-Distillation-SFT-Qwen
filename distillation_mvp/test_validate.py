import json
from pathlib import Path
import tempfile
import unittest

from distillation_mvp.contract import POLICY_VERSION
from distillation_mvp.validate import smoke_rows, validate, write_jsonl


def candidate(family, variant, text, **overrides):
    return {
        "id": f"mvp-t01-{family:02}-{variant}",
        "family_id": f"mvp-t01-{family:02}",
        "user_input": text,
        "history": [],
        "context": {},
        "policy_version": POLICY_VERSION,
        "source": "codex_synthetic",
        "proposal": "triage",
        "disposition": "classify",
        "scenario": f"scenario_{family}",
        "tags": [],
        "generation_batch": "t01",
        **overrides,
    }


class TestValidation(unittest.TestCase):
    def test_bad_rows_do_not_stop_unrelated_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            input_path = base / "batches" / "t01.jsonl"
            write_jsonl(input_path, [
                candidate(1, 1, " 挂哪个号？ "),
                candidate(1, 2, "想让医生看看，科室怎么选？"),
                candidate(1, 3, "门诊那么多，我先去哪边找？"),
                candidate(2, 1, "挂哪个号！"),
                candidate(2, 2, "triage"),
                candidate(2, 3, "我在给家里人找合适的门诊。"),
            ])
            with input_path.open("ab") as handle:
                handle.write(b"\xff\n{invalid\n")
            output = base / "passed.jsonl"
            rejects = base / "isolated.jsonl"
            report = validate(input_path.parent, output, rejects, base / "quality.json")
            accepted = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            reasons = [json.loads(line)["reason"] for line in rejects.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(report["raw_candidate_count"], 8)
        self.assertEqual(len(accepted), 3)
        self.assertEqual(accepted[0]["user_input"], "挂哪个号？")
        self.assertEqual(report["quarantine_count"], 5)
        self.assertIn("label_in_model_input", reasons)
        self.assertIn("invalid_json", reasons)
        self.assertIn("invalid_utf8", reasons)
        self.assertIn("incomplete_or_excess_family", reasons)
        self.assertTrue(any(reason.startswith("duplicate_input:") for reason in reasons))

    def test_smoke_has_four_intents_and_context(self):
        rows = [
            candidate(1, 1, "挂哪种门诊？"),
            candidate(2, 1, "把日期记给医生。", proposal="preconsult"),
            candidate(3, 1, "挂号窗口在哪？", proposal="info"),
            candidate(4, 1, "写段旅行日记。", proposal="other"),
            candidate(5, 1, "选哪个？", history=[{"role": "assistant", "content": "预约还需要选科。"}]),
            candidate(6, 1, "就它。", proposal=None, disposition="clarify"),
        ]
        smoke = smoke_rows(rows)
        self.assertEqual(len(smoke), 5)
        self.assertEqual({row["proposal"] for row in smoke}, {"triage", "preconsult", "info", "other"})
        self.assertTrue(smoke[-1]["history"])


if __name__ == "__main__":
    unittest.main()
