import json
import re
import tempfile
import unittest
from pathlib import Path

from distillation_mvp.contract import POLICY_VERSION, SYSTEM_PROMPT, input_fingerprint, render_user
from distillation_mvp.evaluate import evaluate, read_frozen, sha256, write_jsonl
from train_qlora import load_tokenized_dataset, render_generation_prompt, tokenize_example


class StubTokenizer:
    unk_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert (tokenize, add_generation_prompt, enable_thinking) == (False, True, False)
        formatted = "".join(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n" for msg in messages)
        return formatted + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def convert_tokens_to_ids(self, token):
        return 1 if token == "<|im_end|>" else self.unk_token_id

    def encode(self, value, *, add_special_tokens):
        assert add_special_tokens is False
        return [1 if token == "<|im_end|>" else ord(token) + 10 for token in re.findall(r"<\|im_end\|>|[\s\S]", value)]


def example(sample_id="s01", scope="teacher_agreement"):
    raw = {"user_input": f"窗口几点关门，编号{sample_id}", "history": [], "context": {},
           "policy_version": POLICY_VERSION}
    return {"id": sample_id, "family_id": f"f-{sample_id}", "evaluation_scope": scope,
            "input_fingerprint": input_fingerprint(raw), "policy_version": POLICY_VERSION,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": render_user(raw)}]}


class TrainingContractTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = StubTokenizer()
        self.prompt = example()["messages"]
        self.completion = {"role": "assistant", "content": "info"}
        self.sft = {"messages": self.prompt + [self.completion], "label_state": "teacher_pseudo",
                    "teacher_source": "jev_live"}

    def test_mvp_and_legacy_share_inference_prefix_and_label_mask(self):
        legacy = {"prompt": self.prompt, "completion": [self.completion]}
        tokenized = tokenize_example(self.sft, self.tokenizer, 2048)
        self.assertEqual(tokenized, tokenize_example(legacy, self.tokenizer, 2048))
        prompt = render_generation_prompt(self.prompt, self.tokenizer)
        prefix = self.tokenizer.encode(prompt, add_special_tokens=False)
        suffix = self.tokenizer.encode("info<|im_end|>", add_special_tokens=False)
        self.assertEqual(tokenized["input_ids"], prefix + suffix)
        self.assertEqual(tokenized["labels"], [-100] * len(prefix) + suffix)
        self.assertEqual(tokenized["attention_mask"], [1] * (len(prefix) + len(suffix)))

    def test_invalid_completion_and_overflow_are_rejected(self):
        wrong = {"messages": self.prompt + [{"role": "assistant", "content": "other because ..."}]}
        with self.assertRaisesRegex(ValueError, "four labels"):
            tokenize_example(wrong, self.tokenizer, 2048)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            tokenize_example(self.sft, self.tokenizer, 1)

    def test_fixture_yields_tokens_only_in_validation_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "train.jsonl"
            write_jsonl(dataset, [self.sft])
            self.assertEqual(len(load_tokenized_dataset(dataset, self.tokenizer, 2048)), 1)
            write_jsonl(dataset, [{**self.sft, "label_state": "teacher_fixture", "teacher_source": "jev_mock"}])
            with self.assertRaisesRegex(ValueError, "train.jsonl:1:.*requires teacher_pseudo"):
                load_tokenized_dataset(dataset, self.tokenizer, 2048)
            self.assertEqual(len(load_tokenized_dataset(dataset, self.tokenizer, 2048, allow_fixture=True)), 1)

    def test_human_reviewed_rows_need_their_provenance(self):
        reviewed = {**self.sft, "label_state": "human_reviewed",
                    "human_review": {"annotator": "nayang", "review_batch_id": "divergence-review-20261208"}}
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "train.jsonl"
            write_jsonl(dataset, [reviewed])
            self.assertEqual(len(load_tokenized_dataset(dataset, self.tokenizer, 2048)), 1)
            write_jsonl(dataset, [{**reviewed, "human_review": {"review_batch_id": "divergence-review-20261208"}}])
            with self.assertRaisesRegex(ValueError, "train.jsonl:1:.*requires teacher_pseudo"):
                load_tokenized_dataset(dataset, self.tokenizer, 2048)


class EvaluationContractTest(unittest.TestCase):
    def test_frozen_eval_rejects_file_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval.jsonl"
            manifest = Path(directory) / "manifest.json"
            sample = example()
            write_jsonl(path, [sample])
            manifest.write_text(json.dumps({"policy_version": POLICY_VERSION,
                                            "outputs": {path.name: {"sha256": sha256(path)}}}), encoding="utf-8")
            self.assertEqual(read_frozen(path, manifest)[0], [sample])
            write_jsonl(path, [sample, example("s02")])
            with self.assertRaisesRegex(ValueError, "frozen manifest"):
                read_frozen(path, manifest)

    def test_live_and_independent_references_have_distinct_denominators(self):
        rows = [example(), example("s02"), example("s03"),
                example("clarify", "clarify"), example("risk", "high_risk")]
        outputs = ["info\n", "解释后输出 info", "triage", "other", ""]
        predictions = [{"id": row["id"], "input_fingerprint": row["input_fingerprint"], "raw_output": raw}
                       for row, raw in zip(rows, outputs)]
        first, second, third, _, high_risk = rows
        teacher = {"collection_status": "ok", "format_valid": True, "source": "jev_live", "prediction": "info",
                   "raw_response": {"answers": {"intent": {"choice": "info"}}}}
        ledger = [{**first, **teacher, "collection_status": "pending"}, {**first, **teacher},
                  {**second, **teacher}, {**third, **teacher, "source": "jev_mock"}, {**high_risk, **teacher}]
        gold = [{**first, "source": "independent_human_gold", "label_state": "human_approved",
                 "review_batch_id": "fixture", "label": "other"}]
        report, _, diagnostics = evaluate(rows, predictions, ledger, gold)
        self.assertEqual(report["teacher_agreement"]["eligible"], 3)
        self.assertEqual(report["teacher_agreement"]["matched"], 2)
        self.assertEqual(report["teacher_agreement"]["agreement"], 0.5)
        self.assertEqual(report["teacher_agreement"]["invalid_model_outputs_on_matched"], 1)
        self.assertEqual(report["independent_accuracy"]["matched"], 1)
        self.assertEqual(report["independent_accuracy"]["accuracy"], 0)
        self.assertEqual(report["diagnostic_slices"]["clarify"]["model_output_counts"], {"other": 1})
        self.assertEqual(diagnostics["high_risk"][0]["evaluation_scope"], "high_risk")
        self.assertIsNone(evaluate(rows, predictions)[0]["independent_accuracy"]["accuracy"])
        with self.assertRaisesRegex(ValueError, "provenance"):
            evaluate(rows, predictions, ledger, [{**gold[0], "label_state": "teacher_pseudo"}])
        with self.assertRaisesRegex(ValueError, "cover every frozen ID"):
            evaluate(rows, predictions[:-1], ledger, gold)
        conflicted = {**first, **teacher, "prediction": "triage",
                      "raw_response": {"answers": {"intent": {"choice": "triage"}}}}
        self.assertEqual(evaluate(rows, predictions, ledger + [conflicted])[0]["teacher_agreement"]["matched"], 1)


if __name__ == "__main__":
    unittest.main()
