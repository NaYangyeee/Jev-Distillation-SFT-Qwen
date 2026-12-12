import unittest
from copy import deepcopy

from distillation_mvp.compare_runs import check_comparable, render_report
from distillation_mvp.contract import POLICY_VERSION
from distillation_mvp.evaluate import classification_metrics, output_metrics


def comparable_pair():
    predictions = {"sample": "triage"}
    outputs = output_metrics([{"parsed_label": "triage", "latency_s": 0.12}])
    challenge = {**outputs, "model_output_counts": {"triage": 1}}
    e0 = {
        "experiment": "E0", "prediction_source": "model_generation", "adapter": None,
        "model_commit": "a" * 40, "model_config_sha256": "b" * 64,
        "tokenizer_sha256": "c" * 64, "chat_template_sha256": "d" * 64,
        "evaluation_sha256": "e" * 64, "teacher_ledger_sha256": "f" * 64,
        "policy_version": POLICY_VERSION, "quantization": "none", "dtype": "bf16",
        "base_dtypes": ["torch.bfloat16"], "decoding": "greedy", "thinking_enabled": False,
        "max_new_tokens": 12, "backend": "transformers", "gpu": "test GPU",
        "versions": {"torch": "test", "transformers": "test", "tokenizers": "test"},
        "teacher_agreement": classification_metrics(predictions, {"sample": "info"}, "agreement"),
        "independent_accuracy": classification_metrics(predictions, {}, "accuracy"),
        "model_outputs": outputs, "diagnostic_slices": {"clarify": challenge, "high_risk": challenge},
    }
    e1 = deepcopy(e0)
    e1.update({"experiment": "E1", "adapter": "test-adapter", "adapter_sha256": "1" * 64})
    e1["versions"]["peft"] = "test"
    e1["teacher_agreement"] = classification_metrics({"sample": "info"}, {"sample": "info"}, "agreement")
    return e0, e1


class CompareRunTests(unittest.TestCase):
    def test_render_uses_distinct_denominators_and_null_independent_accuracy(self):
        e0, e1 = comparable_pair()
        report = render_report(e0, e1, [("E0", "baseline/metrics.json", "2" * 64)])
        self.assertIn("| 教师一致率 | 0.00% | 100.00% |", report)
        self.assertIn("| 独立准确率 | null | null |", report)
        self.assertIn("E0 教师参考混淆矩阵", report)
        self.assertIn("E1 教师参考混淆矩阵", report)
        self.assertIn("| P95 延迟（ms） | 120.00 | 120.00 |", report)
        self.assertIn("### 澄清", report)
        self.assertIn("### 高风险", report)

    def test_rejects_replay_and_mismatched_provenance(self):
        for field, value in (
            ("prediction_source", "offline_predictions_file"),
            ("model_commit", "c" * 40),
            ("teacher_ledger_sha256", "1" * 64),
            ("tokenizer_sha256", "e" * 64),
            ("independent_gold_sha256", "2" * 64),
            ("adapter_sha256", "test"),
        ):
            with self.subTest(field=field):
                e0, e1 = comparable_pair()
                e1[field] = value
                with self.assertRaises(ValueError):
                    check_comparable(e0, e1)

    def test_rejects_different_shared_runtime_and_unbacked_gold(self):
        e0, e1 = comparable_pair()
        e1["versions"]["torch"] = "other"
        with self.assertRaisesRegex(ValueError, "version mismatch: torch"):
            check_comparable(e0, e1)
        e0, e1 = comparable_pair()
        e1["independent_accuracy"]["accuracy"] = 1.0
        with self.assertRaisesRegex(ValueError, "must be null"):
            check_comparable(e0, e1)
