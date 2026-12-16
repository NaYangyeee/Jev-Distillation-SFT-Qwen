import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from distillation_mvp.contract import LABELS, POLICY_VERSION, input_fingerprint, load_jsonl
from distillation_mvp.p3_dataset import E1, ROOT, export_dataset
from distillation_mvp.tests.test_training import StubTokenizer
from distillation_mvp.training_runtime import sha256, validate_checkpoint, verify_data_manifest, write_json
from distillation_mvp.validate import write_jsonl
from train_qlora import load_tokenized_dataset, render_generation_prompt


def fixture(key, label, **fields):
    row = {"id": key, "family_id": f"family-{key}", "disposition": "classify",
           "user_input": f"请帮我查看窗口 {key}", "history": [], "context": {},
           "policy_version": POLICY_VERSION, "proposal": "other", **fields}
    identity = {"sample_id": key, "input_fingerprint": input_fingerprint(row), "policy_version": POLICY_VERSION}
    teachers = {
        p: {**identity, "provider": p, "requested_model": p, "model_version": p, "prediction": label,
            "raw_response": label, "format_valid": True, "error": None, "usage": None, "source": "fixture"}
        for p in ("jev", "gpt", "claude")
    }
    return {**row, **identity, "teachers": teachers, "status": "teacher_consensus", "final_label": label}


class DatasetTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "sft"
        self.dev = [fixture(f"d{i}", label) for i, label in enumerate(LABELS)]
        self.row = fixture("t1", "info")

    def export(self, **options):
        return export_dataset([self.row], self.dev, self.out, version="v1", dev_version="dev-1",
                              allow_fixture=True, **options)

    def test_adjudication_sft_and_response_only_loss_mask(self):
        self.row["teachers"]["claude"].update(prediction="other", raw_response="other")
        self.row.update(status="human_adjudicated", final_label="triage", reviewer="Nayang",
                        reason="review rationale", disagreement_reason="two_vs_one")
        manifest = self.export()
        self.assertEqual(manifest, self.export())
        self.assertEqual(manifest["state_counts"]["train"], {"human_adjudicated": 1})
        self.assertEqual(manifest["dev_version"], "dev-1")
        path = self.out / "train.jsonl"
        row, = load_jsonl(path)
        self.assertEqual(row["evidence"], self.row)
        tokenizer = StubTokenizer()
        with self.assertRaisesRegex(ValueError, "fixture"):
            load_tokenized_dataset(path, tokenizer, 2048)
        encoded, = load_tokenized_dataset(path, tokenizer, 2048, allow_fixture=True)
        prompt = render_generation_prompt(row["messages"][:2], tokenizer)
        self.assertNotIn("review rationale", prompt)
        self.assertEqual(set(json.loads(row["messages"][1]["content"])), {"user_input", "history", "context"})
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        target = tokenizer.encode("triage<|im_end|>", add_special_tokens=False)
        self.assertEqual(encoded["input_ids"], prefix + target)
        self.assertEqual(encoded["labels"], [-100] * len(prefix) + target)
        row["messages"][2]["content"] = "other"
        write_jsonl(path, [row])
        with self.assertRaisesRegex(ValueError, "evidence"):
            load_tokenized_dataset(path, tokenizer, 2048, allow_fixture=True)

    def test_unresolved_or_fake_consensus_cannot_enter_sft(self):
        self.row["teachers"]["claude"].update(prediction="other", raw_response="other")
        for status in ("needs_human_review", "teacher_consensus", "human_adjudicated", "quarantined"):
            with self.subTest(status=status), self.assertRaises(ValueError):
                self.row["status"] = status
                self.export()
        self.assertFalse(self.out.exists())

    def test_missing_dev_label_or_missing_e1_rows(self):
        with self.assertRaisesRegex(ValueError, "999"):
            self.export(compare_e1=True)
        self.dev.pop()
        with self.assertRaisesRegex(ValueError, "four final labels"):
            self.export()
        self.assertFalse(self.out.exists())

    def test_family_scenario_and_normalized_input_leakage(self):
        frozen = load_jsonl(ROOT / "eval" / "eval.jsonl")[0]
        self.dev[0]["scenario"] = "cross_split"
        for kwargs, expected in (
            ({"family_id": self.dev[0]["family_id"]}, "family_id"),
            ({"family_id": frozen["family_id"]}, "family_id"),
            ({"scenario": "cross_split"}, "scenario"),
            ({"user_input": self.dev[0]["user_input"] + "？"}, "duplicate"),
            (json.loads(frozen["messages"][1]["content"]), "duplicate"),
        ):
            self.row = fixture("t", "info", **kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, expected):
                self.export()
        self.assertFalse(self.out.exists())

    def test_generated_partition_binding_and_e1_membership(self):
        self.row.update(source="gpt_synthetic")
        with self.assertRaisesRegex(ValueError, "generated partition"):
            self.export()
        self.row.update(partition="dev-v1")
        with self.assertRaisesRegex(ValueError, "generated partition"):
            self.export()
        self.row.update(partition="train-v1")
        self.dev[0].update(source="claude_synthetic", partition="train-v1")
        with self.assertRaisesRegex(ValueError, "generated partition"):
            self.export()
        old = load_jsonl(E1 / "train.jsonl")[0]
        self.dev[0] = fixture(old["id"], LABELS[0])
        with self.assertRaisesRegex(ValueError, "E1 partition"):
            self.export()
        self.dev[0] = fixture("renamed", LABELS[0], **json.loads(old["messages"][1]["content"]))
        with self.assertRaisesRegex(ValueError, "E1 partition"):
            self.export()
        self.dev[0] = fixture("valid", LABELS[0], source="claude_synthetic", partition="dev-v1")
        self.export()

    def test_original_999_input_order_identical_prompt_and_shared_dev(self):
        candidates = {r["id"]: r for r in load_jsonl(ROOT / "candidates" / "validated.jsonl")}
        original = load_jsonl(E1 / "train.jsonl")
        samples = [fixture(r["id"], r["messages"][2]["content"], **candidates[r["id"]])
                   for r in reversed(original)]

        def compare():
            return export_dataset(samples, self.dev, self.out, version="p3-test", dev_version="dev-1",
                                  compare_e1=True, allow_fixture=True)

        original_family = samples[0]["family_id"]
        samples[0]["family_id"] = "changed"
        with self.assertRaisesRegex(ValueError, "E1 input"):
            compare()
        samples[0]["family_id"] = original_family
        manifests = compare()
        control, treatment = self.out / "E1-control", self.out / "E1-C"
        self.assertEqual(sha256(control / "train.jsonl"), sha256(E1 / "train.jsonl"))
        self.assertEqual(sha256(control / "dev.jsonl"), sha256(treatment / "dev.jsonl"))
        rows = load_jsonl(treatment / "train.jsonl")
        self.assertEqual([(r["id"], r["messages"][:2]) for r in rows],
                         [(r["id"], r["messages"][:2]) for r in original])
        for arm, manifest in manifests.items():
            self.assertEqual(manifest["kind"], "p3_fixture")
            files = {s: self.out / arm / f"{s}.jsonl" for s in ("train", "dev")}
            verify_data_manifest(self.out / arm / "manifest.json", files, {s: sha256(p) for s, p in files.items()})


@unittest.skipUnless(all(importlib.util.find_spec(pkg) for pkg in ("torch", "transformers", "peft", "accelerate")),
                     "CPU checkpoint test requires the Project 02 training environment")
class CpuResumeTest(unittest.TestCase):
    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1",
                HF_HUB_DISABLE_TELEMETRY="1")
    def test_real_trainer_checkpoint_round_trip_on_random_cpu_fixture(self):
        """No pretrained weights. Compare resumed and uninterrupted CPU adapter tensors."""
        from peft import LoraConfig, get_peft_model
        from transformers import (Qwen3Config, Qwen3ForCausalLM, Trainer, TrainerCallback,
                                  TrainingArguments, set_seed)

        class StopAfterSave(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                control.should_training_stop = True

        settings = {"rank": 2, "lora_alpha": 4, "lora_dropout": 0.05, "target_modules": ["q_proj", "v_proj"]}
        spec = {"arguments": settings, "data_sha256": {"train": "synthetic-token-fixture"}}
        data = [{"input_ids": [1, n, 2, 3], "attention_mask": [1] * 4, "labels": [-100, -100, 2, 3]}
                for n in (4, 5, 6, 7)]

        def run(path, *, stop=False, checkpoint=None):
            set_seed(42)
            config = Qwen3Config(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=1, head_dim=8, use_cache=False)
            model = get_peft_model(Qwen3ForCausalLM(config), LoraConfig(
                task_type="CAUSAL_LM", r=2, lora_alpha=4, lora_dropout=0.05, target_modules=settings["target_modules"]))
            args = TrainingArguments(output_dir=str(path), use_cpu=True, per_device_train_batch_size=1,
                                     max_steps=2, save_steps=1, learning_rate=0.01, disable_tqdm=True,
                                     report_to="none", dataloader_pin_memory=False, seed=42)
            trainer = Trainer(model=model, args=args, train_dataset=data,
                              callbacks=[StopAfterSave()] if stop else [])
            self.assertEqual(args.device.type, "cpu")
            result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
            self.assertEqual(result.global_step, 1 if stop else 2)
            return {name: p.detach().tolist() for name, p in model.named_parameters() if p.requires_grad}

        with TemporaryDirectory() as folder:
            output = Path(folder)
            write_json(output / "run_manifest.json", {"run_spec": spec})
            first = run(output, stop=True)
            checkpoint = validate_checkpoint(output, output / "checkpoint-1", spec)
            resumed = run(output, checkpoint=checkpoint)
            self.assertNotEqual(first, resumed)
            self.assertEqual(resumed, run(output / "uninterrupted"))
