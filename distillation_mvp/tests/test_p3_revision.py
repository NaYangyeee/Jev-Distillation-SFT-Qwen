"""Integration and negative controls for the joint, versioned intake. CPU only."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from distillation_mvp import p3_guard as guard, p3_intake as intake, p3_revision as rev
from distillation_mvp import p3_jev


class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.files, cls.data = intake._snapshot(current=True)
        cls.raw = guard.strict_rows(rev.ARCHIVE / "review_queue.jsonl")
        cls.items = guard.strict_rows(rev.REVIEWS)

    def test_previous_decisions_preserved_and_corrections_bound(self):
        old, files, initial = intake._snapshot(current=True, revision=False)
        self.assertEqual((old["admitted"], old["quarantined_families"]), (120, 32))
        self.assertEqual(old["reason_families"], {"invalid_history_order": 2, "scenario_drift_review": 32})
        self.assertEqual(self.report["history_or_context_errors"], {})
        self.assertEqual(self.report["reason_families"]["unchanged_input_reassigned_model"], 20)
        self.assertEqual(self.report["reason_families"]["risk_review"], 1)
        self.assertEqual(self.report["revision"]["changed_fields"]["user_input"], 76)
        accepted = intake.by_id(self.data["admitted.jsonl"])
        self.assertTrue(all(accepted[r["id"]] == r for r in initial["admitted.jsonl"]))
        self.assertEqual(len(self.report["near_hits"]), 0)
        with TemporaryDirectory() as tmp:
            for name, blob in files.items():
                (Path(tmp) / name).write_bytes(blob)
            self.assertEqual(intake.read_admitted(Path(tmp) / "admitted.jsonl"), initial["admitted.jsonl"])

    def test_joint_accounting_and_status(self):
        stats, data = self.report, self.data
        self.assertEqual((stats["classification_pending"], stats["admitted"], stats["quarantine"],
                          stats["quarantined_families"], stats["pending_review"]), (216, 144, 72, 24, 144))
        passed = data["admitted.jsonl"]
        self.assertEqual(data["pending_review.jsonl"], passed)
        self.assertEqual(data["reviewable.jsonl"], passed)
        self.assertEqual([stats["sides"][side]["admitted"] for side in ("gpt", "claude")], [108, 36])
        self.assertEqual([len(data[key + ".jsonl"]) for key in ("clarify", "high_risk")], [3, 3])
        all_rows = passed + data["quarantined_rows.jsonl"] + data["clarify.jsonl"] + data["high_risk.jsonl"]
        self.assertEqual(len(intake.by_id(all_rows)), 222)
        self.assertEqual({r["review_status"] for r in all_rows}, {"pending"})
        self.assertFalse(any({"label", "prediction", "final_label"} & r.keys() for r in all_rows))
        self.assertEqual(stats["trainable"], 0)
        self.assertFalse({r["family_id"] for r in passed} & {r["family_id"] for r in data["quarantine.jsonl"]})
        self.assertTrue(all(len(r["ids"]) == 3 for r in data["quarantine.jsonl"]))

    def test_unverified_semantics_and_invalid_history_do_not_escape(self):
        # A valid role sequence alone does not repair a wrong reply or a changed business goal.
        codes = {r["family_id"]: r["reasons"] for r in self.data["quarantine.jsonl"]}
        self.assertIn("scenario_drift_review", codes["mvp-p3claude03-02"])
        self.assertIn("history_context_review", codes["mvp-p3claude06-01"])
        self.assertIn("risk_review", codes["mvp-p3claude14-01"])
        self.assertIn("clarification_review", codes["mvp-p3claude15-02"])
        for roles in (["user"], ["assistant", "assistant"], ["user", "user", "assistant"]):
            row = dict(self.raw[0], history=[{"role": x, "content": "x"} for x in roles])
            with self.assertRaisesRegex(ValueError, "invalid_history_order"):
                guard.check_dialogue(row)
        with self.assertRaisesRegex(ValueError, "stage_history_conflict"):
            guard.check_dialogue(dict(self.raw[0], context={"stage": "unregistered"},
                                      history=[{"role": "assistant", "content": "已挂号成功"}]))

    def test_rehashed_bundle_cannot_be_certified_as_the_archive(self):
        with TemporaryDirectory() as tmp, patch.object(rev, "INBOX", Path(tmp)):
            bundle = Path(tmp) / "claude-r1"
            bundle.mkdir()
            for name in rev.PAYLOAD | {"manifest.json"}:
                copyfile(rev.ARCHIVE / name, bundle / name)
            change = bundle / "changes.jsonl"
            change.write_bytes(change.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "digest conflict"):
                rev._check_revision(bundle)
            change.write_bytes((rev.ARCHIVE / change.name).read_bytes().replace(b"{", b"{ ", 1))
            receipt = bundle / "manifest.json"
            note = json.loads(receipt.read_bytes())
            note["files"][change.name] = sha256(change.read_bytes()).hexdigest()
            receipt.write_bytes(rev._request_bytes(note))
            with self.assertRaisesRegex(ValueError, "archived revision differ"):
                rev.receive(bundle, Path(tmp) / "bad", rev.REVIEWS)
            self.assertFalse((Path(tmp) / "bad").exists())

    def test_evidence_cannot_be_reused_or_edited(self):
        result, _, audit = rev._archived()
        _, source, _, spec, groups = result
        prior = spec["families"][0]
        item = self.items[0]
        current = groups[prior["family_id"]]
        for edit in (dict(reviewer=source["author"]), dict(review_type="human_approved"),
                     dict(anchors={}), dict(previous_family_sha256="0"*64), dict(revised_family_sha256="0"*64),
                     dict(verdict="pass", issues=["risk_review"])):
            with self.assertRaises(ValueError):
                rev._evidence(current, prior, {**item, **edit}, source["author"])
        with TemporaryDirectory() as tmp:
            edited = Path(tmp) / "changed.jsonl"
            items = deepcopy(self.items)
            items[0]["resolution"] += "!"
            edited.write_bytes(intake._bytes(items))
            with patch.object(rev, "REVIEWS", edited), self.assertRaisesRegex(ValueError, "receipt"):
                intake.current_screen()
            with patch.object(rev, "RECEIPT", edited), self.assertRaisesRegex(ValueError, "fingerprint"):
                intake.current_screen()
            edited.write_bytes(intake._bytes(items[:-1]))
            with self.assertRaisesRegex(ValueError, "review set"):
                rev._decide(spec, groups, source, edited, audit)

    def test_ledger_rejects_false_before_text_or_incomplete_inventory(self):
        _, old = rev._prior()
        new = rev._groups(self.raw)
        log = guard.strict_rows(rev.ARCHIVE / "revision_log.jsonl")
        moved = deepcopy(new)
        notes = deepcopy(log)
        first = moved[log[0]["family_id"]][0]
        prior = intake.by_id(old)[log[1]["id"]]
        for key in ("history", "user_input", "context"):
            first[key] = prior[key]
        notes[0].update(after=prior["user_input"], history_after=prior["history"])
        conflicts = rev._ledger(intake.by_id(old), moved, notes)["unchanged_inputs_claimed_rewritten"]
        self.assertEqual(conflicts[first["id"]]["original_id"], prior["id"])
        log[0]["before"] = log[0]["after"]
        with self.assertRaisesRegex(ValueError, "incorrect row log"):
            rev._ledger(intake.by_id(old), new, log)
        with self.assertRaisesRegex(ValueError, "incomplete row log"):
            rev._ledger(intake.by_id(old), new, log[1:])

    def test_hold_cannot_be_reintroduced_by_modifying_generated_files_or_model(self):
        with TemporaryDirectory() as tmp:
            for name, data in self.files.items():
                (Path(tmp) / name).write_bytes(data)
            from distillation_mvp import p3_blind
            with self.assertRaisesRegex(ValueError, "use issue"):
                p3_blind.prepare(Path(tmp) / "reviewable.jsonl", Path(tmp) / "old")
            path = Path(tmp) / "admitted.jsonl"
            path.write_bytes(path.read_bytes() + self.files["quarantined_rows.jsonl"])
            with self.assertRaisesRegex(ValueError, "stale or modified"):
                intake.read_admitted(path)
        row = self.data["quarantined_rows.jsonl"][0]
        group = [r for r in self.data["quarantined_rows.jsonl"] if r["family_id"] == row["family_id"]]
        with self.assertRaises(ValueError):
            p3_jev._check(group)
        with self.assertRaisesRegex(ValueError, "reserved"):
            guard.Reserved(guard.exclusions()).reject(dict(row, family_id=guard.exclusions()[0]["family_id"]))


if __name__ == "__main__":
    unittest.main()
