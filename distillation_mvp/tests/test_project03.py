from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from distillation_mvp.contract import LABELS, POLICY_VERSION, input_fingerprint, load_jsonl
from distillation_mvp.model_loading import check_text_qwen
from distillation_mvp.p3_consensus import PROVIDERS, publish, reconcile, verify_accepted, verify_disagreement
from distillation_mvp.p3_dataset import export_dataset
from distillation_mvp.p3_packets import (E1, LEDGER, ROOT, clean_generation, e1_inputs, generation_tasks,
                                         pilot, prepare_e1, read_packet, write_packets)
from distillation_mvp.project03 import import_shards, run
from distillation_mvp.validate import write_jsonl
from train_qlora import load_tokenized_dataset
from distillation_mvp.tests.test_training import StubTokenizer


def candidate(key):
    return {"id": key, "family_id": "family-" + key, "user_input": "请帮我看看第" + key + "个窗口",
            "policy_version": POLICY_VERSION, "history": [], "context": {}, "proposal": "other",
            "disposition": "classify", "source": "gpt_synthetic",
            "partition": "dev-v1" if key.startswith("D") else "train-v1"}


def triple(row, labels):
    return [{"sample_id": row["id"], "input_fingerprint": input_fingerprint(row), "provider": provider,
             "policy_version": POLICY_VERSION, "prediction": label, "format_valid": True, "error": None,
             "usage": None, "raw_response": label, "source": "fixture", "model_version": "test",
             "requested_model": "test"} for provider, label in zip(PROVIDERS, labels)]


def decision(row, label="info"):
    return {"sample_id": row["id"], "input_fingerprint": input_fingerprint(row), "reviewer": "Nayang",
            "policy_version": POLICY_VERSION, "final_label": label, "reason": "fixture decision",
            "status": "human_adjudicated" if label else "quarantined"}


class Project03Test(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.row = candidate("001")

    def test_fixture_round_trip_including_all_queues_and_mask(self):
        rows = [candidate(str(i)) for i in range(10)]
        rows[8]["disposition"], rows[9]["disposition"] = "clarify", "high_risk"
        results = []
        for row, labels in zip(rows, [
            ["info"] * 3, ["other", "info", "info"], LABELS[:3], ["info", "info", "other"],
            ["other", "info"], ["info"] * 3, ["other"] * 3, ["triage"] * 3,
        ]):
            results.extend(triple(row, labels))
        results[-9].update(error="timeout", format_valid=False, prediction=None)
        results[-6].update(raw_response="other because", format_valid=False, prediction=None)
        results[-3].update(input_fingerprint="e" * 64)
        before, stats = reconcile(rows, results, allow_fixture=True)
        self.assertEqual(stats["counts"], {"teacher_consensus": 1, "needs_human_review": 3, "failures": 3,
                                          "quarantine": 1, "clarify": 1, "high_risk": 1,
                                          "human_adjudicated": 0, "accepted": 1})
        self.assertEqual(stats["disagreements_before_review"], {"two_vs_one": 2, "all_different": 1})
        self.assertEqual(stats["unanimity_among_valid_triples"], 0.25)
        with self.assertRaises(ValueError):
            verify_disagreement(before["needs_human_review"][0])  # mock cannot enter the live review UI
        reviewed, stats = reconcile(rows, results, [decision(rows[1], "triage"), decision(rows[2], None)],
                                    allow_fixture=True)
        publish(self.root / "run", reviewed, stats)
        with self.assertRaises(FileExistsError):
            publish(self.root / "run", reviewed, stats)
        accepted = load_jsonl(self.root / "run/accepted.jsonl")
        self.assertEqual([r["id"] for r in accepted], ["0", "1"])
        self.assertEqual(accepted[1]["final_label"], "triage")
        self.assertEqual(accepted[1]["teachers"], before["needs_human_review"][0]["teachers"])
        self.assertEqual(stats["counts"]["quarantine"], 2)
        self.assertEqual(stats["counts"]["needs_human_review"], 1)
        self.assertIsNone(stats["independent_accuracy"])
        self.assertEqual(reconcile(rows, results)[0]["accepted"], [])
        dev = []
        for i, label in enumerate(LABELS):
            row = candidate("D" + str(i))
            dev.extend(reconcile([row], triple(row, [label] * 3), allow_fixture=True)[0]["accepted"])
        with self.assertRaises(ValueError):
            export_dataset(accepted + reviewed["needs_human_review"], dev, self.root / "bad",
                           version="mock", dev_version="dev-test", allow_fixture=True)
        export_dataset(accepted, dev, self.root / "sft", version="mock", dev_version="dev-test",
                       allow_fixture=True)
        encoded = load_tokenized_dataset(self.root / "sft/train.jsonl", StubTokenizer(), 2048, allow_fixture=True)
        self.assertEqual([x for x in encoded[1]["labels"] if x != -100],
                         StubTokenizer().encode("triage<|im_end|>", add_special_tokens=False))

    def test_rejects_stale_forged_duplicate_and_unrelated_reviews(self):
        row = self.row
        results = triple(row, LABELS[:3])
        review = decision(row)
        for bad in ([review, review], [{**review, "sample_id": "foreign"}],
                    [{**review, "input_fingerprint": "a" * 64}], [{**review, "reason": ""}],
                    [{**review, "reviewer": "Agent"}], [{**review, "policy_version": "old"}]):
            with self.assertRaises(ValueError):
                reconcile([row], results, bad, allow_fixture=True)
        for blocked in (results[:-1], results + [results[0]], triple(row, ["info"] * 3)):
            with self.assertRaises(ValueError):
                reconcile([row], blocked, [review], allow_fixture=True)
        duplicate, _ = reconcile([row], results + [results[0]], allow_fixture=True)
        self.assertEqual(len(duplicate["quarantine"]), 1)
        results[-1]["prediction"] = "other"
        invalid, _ = reconcile([row], results, allow_fixture=True)
        self.assertEqual(len(invalid["failures"]), 1)
        self.assertFalse(invalid["needs_human_review"])

    def test_packet_blinding_and_manual_cache_join(self):
        row = self.row
        packet = self.root / "pilot"
        write_packets([row], packet, scope="test")
        self.assertEqual(read_packet(packet), [row])
        request, = load_jsonl(packet / "requests/part-0001.jsonl")
        self.assertEqual(set(request), {"state", "instructions", "criteria"})
        self.assertEqual(set(request["state"]), {"user_input", "history", "context"})
        record, = triple(row, ["triage"])
        record.update(source="live", ledger_source="jev_live", requested_model="jev", model_version="jev-1",
                      http_status=200, raw_response={"data": {"model": "jev-1",
                                                              "answers": {"intent": {"choice": "triage"}}}})
        records = [record]
        for provider in PROVIDERS[1:]:
            form, = load_jsonl(packet / "forms" / provider / "part-0001.jsonl")
            self.assertNotEqual(form["sample_id"], row["id"])
            path, cache = self.root / "import.jsonl", self.root / provider
            write_jsonl(path, [{**form, "model_version": provider + "-pinned", "raw_response": "info"}])
            records.extend(import_shards([row], [path], provider, provider + "-pinned", cache))
            previous = cache.read_bytes()
            import_shards([row], [path], provider, provider + "-pinned", cache)
            self.assertEqual(previous, cache.read_bytes())
        repeated = {**records[-1], "requested_model": "gpt-pinned", "model_version": "gpt-pinned"}
        self.assertEqual(len(reconcile([row], records[:-1] + [repeated])[0]["quarantine"]), 1)
        queues, _ = reconcile([row], records)
        verify_disagreement(queues["needs_human_review"][0])
        accepted, = reconcile([row], records, [decision(row)])[0]["accepted"]
        verify_accepted(accepted)
        with self.assertRaises(ValueError):
            verify_accepted({**accepted, "status": "teacher_consensus"})
        write_jsonl(packet / "private/jev.jsonl", [record])
        with self.assertRaisesRegex(ValueError, "provenance"):
            read_packet(packet)
        write_jsonl(packet / "requests/part-0001.jsonl", [{**request, "proposal": "other"}])
        with self.assertRaises(ValueError):
            read_packet(packet)

    def test_generation_contract_quarantine_and_prior_exclusion(self):
        tasks = list(generation_tasks())
        self.assertEqual(len(tasks), 66)
        task = tasks[0]
        batch = task["generation_batch"]
        family = f"mvp-{batch}-01"
        rows = [{"id": f"{family}-{i}", "family_id": family, "generation_batch": batch,
                 "generator_model": "GPT-6 (Codex)", "scenario": "fixture_window", "tags": [],
                 "user_input": f"请查新门诊区域的服务点{i}", "history": [], "context": {},
                 "proposal": "info", "disposition": "classify"} for i in (1, 2, 3)]
        path = self.root / "gen.jsonl"
        write_jsonl(path, rows + [{**rows[0], "generation_batch": "foreign"}])
        report = clean_generation([path], "dev-v1", self.root / "first", fixture_root=self.root)
        self.assertEqual(report["by_disposition"]["classify"], 3)
        self.assertEqual(report["quarantine_events"], 1)
        fresh = read_packet(self.root / "first/packet")
        self.assertEqual(fresh[0]["source"], "gpt_synthetic")
        report = clean_generation([path], "dev-v1", self.root / "again",
                                  exclude=[self.root / "first/classify.jsonl"], fixture_root=self.root)
        self.assertEqual(report["by_disposition"]["classify"], 0)

    def test_original_training_selection_has_four_strata_and_distinct_families(self):
        train = load_jsonl(E1 / "train.jsonl")
        sample = pilot(train, {r["id"]: r["messages"][2]["content"] for r in train})
        self.assertEqual(len({r["family_id"] for r in sample}), 100)
        for label in LABELS:
            self.assertEqual(sum(r["messages"][2]["content"] == label for r in sample), 25)
        excluded = {r["family_id"] for path in (E1 / "dev.jsonl", ROOT / "eval/eval.jsonl")
                    for r in load_jsonl(path)}
        self.assertFalse(excluded & {r["family_id"] for r in sample})

    @unittest.skipUnless(LEDGER.exists(), "original private JEV ledger not installed")
    def test_original_jev_ledger_and_pilot_gate(self):
        rows, records = e1_inputs()
        self.assertEqual(len(records), 999)
        self.assertEqual(len(rows), 999)
        # Rebuilding from the train-only allowlist must preserve the original
        # operator packet byte-for-byte, including serialized key order.
        from hashlib import sha256
        replay = self.root / "pilot-replay"
        prepare_e1(replay)
        receipt = (replay / "manifest.json").read_text(encoding="utf-8").replace("\n", "\r\n")
        self.assertEqual(sha256(receipt.encode("utf-8")).hexdigest(),
                         "076272d37b73bb82bf0649974baf1d47a1182cd694db8c8731da19ceaa352b8d")
        self.assertEqual(len(read_packet(replay)), 100)
        path = self.root / "empty.jsonl"
        write_jsonl(path, [])
        with self.assertRaisesRegex(ValueError, "reconciled pilot"):
            prepare_e1(self.root / "full", passed_pilot=path)

    def test_expansion_only_assigns_899_and_carries_decisions(self):
        # Simulate all three external authorities inside a temporary test, never in the real packet.
        rows = [candidate(f"{i:04}") for i in range(999)]
        labels = {row["id"]: LABELS[i % 4] for i, row in enumerate(rows)}
        records = {}
        for row in rows:
            label = labels[row["id"]]
            item, = triple(row, [label])
            item.update(source="live", ledger_source="jev_live", requested_model="jev", model_version="jev-test",
                        http_status=200, raw_response={"data": {"model": "jev-test",
                                                               "answers": {"intent": {"choice": label}}}})
            records[row["id"]] = item
        sample = pilot(rows, labels)
        results = []
        for i, row in enumerate(sample):
            label = labels[row["id"]]
            results.append(records[row["id"]])
            for item in triple(row, [label] * 3)[1:]:
                model = item["provider"] + "-test"
                item.update(source="manual_import", requested_model=model, model_version=model)
                if i == 0 and item["provider"] == "gpt":
                    different = "other" if label != "other" else "info"
                    item.update(raw_response=different, prediction=different)
                results.append(item)
        approved = reconcile(sample, results, [decision(sample[0])])[0]["accepted"]
        write_jsonl(self.root / "approved.jsonl", approved)
        packet = self.root / "extended"
        with patch("distillation_mvp.p3_packets.e1_inputs", return_value=(rows, records)):
            manifest = prepare_e1(packet, passed_pilot=self.root / "approved.jsonl")
        self.assertEqual((manifest["count"], manifest["carried"], manifest["total"]), (899, 100, 999))
        self.assertFalse({r["id"] for r in sample} & {r["id"] for r in read_packet(packet)})
        status = run(SimpleNamespace(command="resolve", packet=packet, gpt=None, claude=None,
                                     ledger=None, reviews=None, output=self.root / "snapshot"))
        self.assertEqual(status["counts"]["accepted"], 100)
        self.assertEqual(status["counts"]["failures"], 899)
        self.assertEqual(status["counts"]["human_adjudicated"], 1)

    def test_model_size_boundary(self):
        config = SimpleNamespace(model_type="qwen3", hidden_size=2560, num_hidden_layers=36,
                                 intermediate_size=9728, num_attention_heads=32, num_key_value_heads=8)
        check_text_qwen(config)
        config.hidden_size = 4096
        with self.assertRaisesRegex(ValueError, "Qwen3-4B"):
            check_text_qwen(config)
