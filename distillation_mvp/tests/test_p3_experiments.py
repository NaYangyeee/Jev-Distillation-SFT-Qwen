"""Offline experiments. Simulated responses stay entirely within disposable test directories."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from distillation_mvp import p3_experiments as exp, p3_jev
from distillation_mvp.contract import LABELS, input_fingerprint
from distillation_mvp.evaluate import EXPERIMENTS
from distillation_mvp.tests.test_p3_jev import accepted_examples, queued
from distillation_mvp.tests.test_training import StubTokenizer
from distillation_mvp.training_runtime import sha256, verify_data_manifest, write_json
from distillation_mvp.validate import write_jsonl
from train_qlora import load_tokenized_dataset


def dev_examples():
    strata = exp.read(exp.MATRIX)["families"]
    rows = []
    for i in range(100):
        family = f"dev-v2-test-{i}"
        row = dict(queued(1)[0], id=family + "-1", family_id=family, partition="dev-v2",
                   stratum=strata[i % len(strata)]["family"], scenario=f"mock_case_{i}",
                   user_input=f"测试问题{i}号", family_size=1, generation_batch="test")
        row["input_fingerprint"] = input_fingerprint(row)
        rows.append(row)
    accepted, _ = accepted_examples(rows)
    for i, row in enumerate(accepted):
        label = LABELS[i % 4]
        row["final_label"] = label
        for provider, record in row["teachers"].items():
            record["prediction"] = label
            if provider == "jev":
                record["raw_response"]["data"]["answers"]["intent"]["choice"] = label
            else:
                record["raw_response"] = label
    return accepted


class ExperimentTest(unittest.TestCase):
    def test_current_offline_plan_is_unlabelled_immutable_and_not_a_training_package(self):
        rows = queued(21)
        with tempfile.TemporaryDirectory() as tmp, patch.object(p3_jev, "read_admitted", return_value=rows):
            root = Path(tmp)
            admitted = root / "admitted.jsonl"
            write_jsonl(admitted, rows)
            intake = {"schema": "p3-intake-v2", "admitted": len(rows), "quarantine": 0,
                      "challenges_excluded": {}, "outputs": {"admitted.jsonl": {"sha256": sha256(admitted)}}}
            write_json(root / "manifest.json", intake)
            directory, output = root / "plan", root / "comparison"
            p3_jev.prepare(rows, sha256(admitted), directory)
            report = exp.offline(admitted, directory, output)
            self.assertEqual(report, exp.offline(admitted, directory, output))
            self.assertEqual(report["pending_jev"], len(rows))
            self.assertEqual(report["trainable_additions"], 0)
            self.assertEqual(report["e1plus_rows_if_all_approved"], 999 + len(rows))
            self.assertIsNone(report["published_dev_sha256"])
            self.assertNotIn("train.jsonl", report["outputs"])
            pending = exp.strict_rows(output / "pending.jsonl")
            self.assertCountEqual([r["id"] for r in pending], [r["id"] for r in rows])
            for item in pending:
                self.assertEqual(set(item), {"id", "input_fingerprint", "phase", "batch", "line"})
                batch = exp.strict_rows(directory / item["batch"])
                self.assertEqual(batch[item["line"] - 1]["id"], item["id"])
            experiment = exp.read(output / "experiments.json")
            self.assertEqual(experiment["dev"]["targets"]["rows_per_family"], 3)
            self.assertFalse(experiment["dev"]["packaging_enabled"])
            self.assertIn(report["version"], " ".join(experiment["arms"]["E1+"]["train"]))
            self.assertIsNone(exp.read(output / "human_evaluation.json")["independent_accuracy"])
            self.assertIsNone(exp.read(output / "budget.json")["total"]["fiat_cost"])
            with self.assertRaisesRegex(ValueError, "different package"):
                exp.offline(admitted, directory, output, currency="CNY", cost_per_credit="0.01")
            (directory / "smoke.jsonl").write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "different package"):
                exp.offline(admitted, directory, output)

    def test_three_arms_one_precision_and_no_e0_adapter(self):
        arms = exp.plan(exp.load_config())["arms"]
        self.assertEqual(set(arms), {"E0", "E1", "E1+"})
        self.assertIsNone(arms["E0"]["train"])
        self.assertNotIn("--adapter", arms["E0"]["evaluate"])
        for arm, commands in arms.items():
            self.assertIn(arm, EXPERIMENTS)
            for cmd in filter(None, commands.values()):
                self.assertEqual(cmd[cmd.index("--model") + 1], "Qwen/Qwen3-4B")
                self.assertEqual(cmd[cmd.index("--dtype") + 1], "bf16")
                self.assertEqual(cmd[cmd.index("--quantization") + 1], "none")
            if arm != "E0":
                self.assertIn("--local-files-only", commands["train"])
                self.assertIn("--data-manifest", commands["train"])

    def test_dev_rejects_reassigned_families_inputs_and_missing_class_coverage(self):
        dev = dev_examples()
        with self.assertRaisesRegex(ValueError, "reserved id or family"):
            exp.validate_dev(dev, [exp._identity(dev[0])])
        renamed = dict(dev[0], id="test", family_id="test", scenario="unrelated")
        with self.assertRaisesRegex(ValueError, "duplicate reserved input"):
            exp.validate_dev(dev, [exp._identity(renamed)])
        with self.assertRaisesRegex(ValueError, "25 accepted"):
            exp.validate_dev(dev[:-1], [])
        for change in ({"status": "agent_review"}, {"family_size": 3}, {"partition": "train-v1"},
                       {"generator_model": "unknown"}, {"tags": ["high_risk"]},
                       {"disposition": "clarify"}, {"input_fingerprint": "a" * 64}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                exp.validate_dev([{**dev[0], **change}, *dev[1:]], [])

    def test_both_arms_load_identical_100_row_dev_and_detect_manifest_drift(self):
        with tempfile.TemporaryDirectory(prefix="simulated-test-only-") as tmp:
            here = Path(tmp)
            dev = here / "dev-v2/accepted.jsonl"
            write_jsonl(dev, dev_examples())
            cfg = exp.load_config()
            extension = here / "extension"
            cfg["arms"]["E1+"] = str(extension / "train.jsonl")
            sample = [dict(row, scenario="example_" + row["family_id"]) for row in queued(2)]
            accepted, ready = accepted_examples(sample)
            from distillation_mvp.p3_intake import _snapshot
            pin_v1 = _snapshot()[0]["outputs"]["admitted.jsonl"]["sha256"]
            p3_jev.export(sample, accepted, ready, extension, {"admission_sha256": pin_v1})
            receipt = extension / "manifest.json"
            pin = sha256(receipt)
            with patch.object(exp, "RUN", here / "test-only"):
                packages = exp.prepare(cfg, dev, pin, sha256(dev))
                self.assertEqual(packages["E1"]["outputs"]["dev.jsonl"],
                                 packages["E1+"]["outputs"]["dev.jsonl"])
                for arm, count in (("E1", 999), ("E1+", 1005)):
                    path = exp.RUN / arm / "data"
                    splits = {s: path / f"{s}.jsonl" for s in ("train", "dev")}
                    digests = {s: sha256(p) for s, p in splits.items()}
                    verify_data_manifest(path / "manifest.json", splits, digests)
                    self.assertEqual(len(load_tokenized_dataset(splits["dev"], StubTokenizer(), 4096)), 100)
                    self.assertEqual(len(load_tokenized_dataset(splits["train"], StubTokenizer(), 4096)), count)
                write_json(receipt, {**exp.read(receipt), "admission_sha256": "a"*64})
                with self.assertRaisesRegex(ValueError, "legacy v1"):
                    exp.prepare(cfg, dev, sha256(receipt), sha256(dev))
                receipt.write_bytes(receipt.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "manifest"):
                    exp.prepare(cfg, dev, pin, sha256(dev))

    def test_checkpoint_structure_is_not_resume_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            spec = {"arguments": {"rank": 16, "lora_alpha": 32, "lora_dropout": 0.05,
                                  "target_modules": ["q_proj", "v_proj"]}}
            write_json(path / "run_manifest.json", {"run_spec": spec})
            ck = path / "checkpoint-2"
            ck.mkdir()
            self.assertIn("missing", exp.audit_checkpoints(path)[ck.name])
            for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors"):
                (ck / name).write_bytes(b"dummy")
            write_json(ck / "adapter_config.json", {**spec["arguments"], "r": 16})
            write_json(ck / "trainer_state.json", {"global_step": 2, "max_steps": 4})
            self.assertEqual(exp.audit_checkpoints(path)[ck.name], "eligible_against_saved_spec_only")
            write_json(ck / "trainer_state.json", {"global_step": 2, "max_steps": 2})
            self.assertIn("already reached", exp.audit_checkpoints(path)[ck.name])
            with self.assertRaisesRegex(ValueError, "cannot resume"):
                exp.validate_checkpoint(path, ck, json.loads('{"arguments":{"rank":1}}'))
