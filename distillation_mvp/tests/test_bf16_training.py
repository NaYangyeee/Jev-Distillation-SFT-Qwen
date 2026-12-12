import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from distillation_mvp.evaluate import classification_metrics
from distillation_mvp.model_loading import check_text_qwen, load_qwen, model_revision
from distillation_mvp.training_runtime import validate_checkpoint, write_json
from train_qlora import pad_features


class ModelLoadingTest(unittest.TestCase):
    def test_nonquantized_load_has_no_bitsandbytes_and_checks_weight_dtype(self):
        torch = SimpleNamespace(bfloat16="bf16", float16="fp16", version=SimpleNamespace(cuda="test"),
                                device=lambda kind, index: f"{kind}:{index}")
        torch.cuda = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.is_bf16_supported.return_value = True
        torch.cuda.current_device.return_value = 0
        model = Mock()
        model.is_quantized = False
        parameter = Mock()
        parameter.is_floating_point.return_value = True
        parameter.dtype = torch.bfloat16
        model.parameters.return_value = [parameter]
        model.to.return_value = model
        from_pretrained = Mock(return_value=model)
        transformers = SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(from_pretrained=from_pretrained))

        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            self.assertIs(load_qwen("text-qwen", quantization="none"), model)
            parameter.dtype = torch.float16
            with self.assertRaisesRegex(RuntimeError, "unquantized bf16"):
                load_qwen("text-qwen", quantization="none")

        self.assertEqual(from_pretrained.call_args.kwargs["torch_dtype"], torch.bfloat16)
        self.assertNotIn("quantization_config", from_pretrained.call_args.kwargs)
        self.assertNotIn("device_map", from_pretrained.call_args.kwargs)
        model.to.assert_called_once_with("cuda:0")

    def test_nf4_retains_double_quantization_and_explicit_cuda_device(self):
        torch = SimpleNamespace(bfloat16="bf16", version=SimpleNamespace(cuda="test"), cuda=Mock())
        torch.cuda.current_device.return_value = 0
        config = Mock()
        from_pretrained = Mock()
        transformers = SimpleNamespace(BitsAndBytesConfig=config,
                                       AutoModelForCausalLM=SimpleNamespace(from_pretrained=from_pretrained))
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            load_qwen("text-qwen")
        config.assert_called_once_with(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype="bf16")
        self.assertEqual(from_pretrained.call_args.kwargs["device_map"], {"": 0})

    def test_model_config_rejects_vl_quantized_and_mismatched_revision(self):
        with self.assertRaisesRegex(ValueError, "requires text Qwen3"):
            check_text_qwen(SimpleNamespace(model_type="qwen3_vl"))
        with self.assertRaisesRegex(ValueError, "unquantized"):
            check_text_qwen(SimpleNamespace(model_type="qwen3", quantization_config={"bits": 4}))
        with self.assertRaisesRegex(ValueError, "differs from requested revision"):
            model_revision("Qwen/Qwen3-8B", "a" * 40, SimpleNamespace(_commit_hash="b" * 40))


class CheckpointTest(unittest.TestCase):
    def test_resume_checks_data_identity_and_full_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            checkpoint = output / "checkpoint-10"
            checkpoint.mkdir()
            spec = {"data_sha256": {"train": "fixed"},
                    "arguments": {"rank": 16, "lora_alpha": 32, "lora_dropout": .05,
                                  "target_modules": ["q_proj", "v_proj"]}}
            write_json(output / "run_manifest.json", {"run_spec": spec})
            write_json(checkpoint / "trainer_state.json", {"global_step": 10, "max_steps": 20})
            write_json(checkpoint / "adapter_config.json", {"r": 16, "lora_alpha": 32, "lora_dropout": .05,
                                                           "target_modules": ["v_proj", "q_proj"]})
            (checkpoint / "adapter_model.safetensors").write_bytes(b"test adapter")
            with self.assertRaisesRegex(ValueError, "optimizer"):
                validate_checkpoint(output, checkpoint, spec)
            for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                (checkpoint / name).write_bytes(b"test state")
            self.assertEqual(validate_checkpoint(output, checkpoint, spec), checkpoint.resolve())
            with self.assertRaisesRegex(ValueError, "changed model, data"):
                validate_checkpoint(output, checkpoint, {**spec, "data_sha256": {"train": "new"}})
            write_json(checkpoint / "trainer_state.json", {"global_step": 11, "max_steps": 20})
            with self.assertRaisesRegex(ValueError, "step does not match"):
                validate_checkpoint(output, checkpoint, spec)


class MetricAndPaddingTest(unittest.TestCase):
    def test_padding_masks_every_added_label(self):
        features = [
            {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]},
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3]},
        ]
        self.assertEqual(pad_features(features, 0), {
            "input_ids": [[1, 2, 0], [1, 2, 3]], "attention_mask": [[1, 1, 0], [1, 1, 1]],
            "labels": [[-100, 2, -100], [-100, 2, 3]],
        })

    def test_invalid_predictions_are_false_negatives_and_visible_in_matrix(self):
        report = classification_metrics({"a": "info", "b": None, "c": "info"},
                                        {"a": "info", "b": "info", "c": "triage"}, "agreement")
        self.assertEqual(report["agreement"], 1 / 3)
        self.assertEqual(report["micro_f1"], 2 / 5)
        self.assertEqual(report["per_label"]["info"]["precision"], .5)
        self.assertEqual(report["per_label"]["info"]["recall"], .5)
        self.assertEqual(report["confusion_matrix"]["info"]["invalid"], 1)


if __name__ == "__main__":
    unittest.main()
