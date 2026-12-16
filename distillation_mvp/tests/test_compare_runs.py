import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from distillation_mvp.compare_runs import check_comparable, render_report
from distillation_mvp.contract import POLICY_VERSION
from distillation_mvp.evaluate import classification_metrics, output_metrics
from distillation_mvp.contract import LABELS, load_jsonl
from distillation_mvp.p3_dataset import E1, ROOT, export_dataset
from distillation_mvp.tests.test_p3_dataset import fixture
from distillation_mvp.training_runtime import sha256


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
    def test_paired_adapters_and_configuration_drift(self):
        def simulated(key, label, **fields):
            row = fixture(key, label, **fields)
            row["teachers"]["jev"].update(
                source="live", ledger_source="jev_live", http_status=200,
                raw_response={"model": "jev", "answers": {"intent": {"choice": label}}})
            for provider in ("gpt", "claude"):
                row["teachers"][provider]["source"] = "manual_import"
            return row

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidates = {r["id"]: r for r in load_jsonl(ROOT / "candidates/validated.jsonl")}
            train = [simulated(r["id"], r["messages"][-1]["content"], **candidates[r["id"]])
                     for r in load_jsonl(E1 / "train.jsonl")]
            dev = [simulated(f"dev{i}", label) for i, label in enumerate(LABELS)]
            manifests = export_dataset(train, dev, root, version="test", dev_version="dev1", compare_e1=True)
            a, b = comparable_pair()
            for arm, run in zip(("E1-control", "E1-C"), (a, b)):
                manifest = manifests[arm]
                run.update(experiment=arm, adapter=arm, adapter_sha256=sha256(root / arm / "train.jsonl"),
                           evaluation_sha256=manifest["frozen_eval_sha256"], run_manifest_sha256="1" * 64,
                           system_prompt_sha256=manifest["system_prompt_sha256"])
                run["versions"]["peft"] = "test"
                run["run_spec"] = {
                    **{k: run[k] for k in ("model_commit", "model_config_sha256",
                                           "tokenizer_sha256", "chat_template_sha256")},
                    "arguments": {"seed": 42, "dtype": "bf16", "quantization": "none"},
                    "data_sha256": {s: sha256(root / arm / f"{s}.jsonl") for s in ("train", "dev")},
                    "data_manifest_sha256": sha256(root / arm / "manifest.json"),
                }
            self.assertIn("E1-C 教师参考混淆矩阵", render_report(a, b, [], paired_data=root))
            b["run_spec"]["arguments"]["seed"] += 1
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                check_comparable(a, b, paired_data=root)
            b["run_spec"]["arguments"]["seed"] -= 1
            (root / "E1-C/dev.jsonl").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dev digest"):
                check_comparable(a, b, paired_data=root)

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
