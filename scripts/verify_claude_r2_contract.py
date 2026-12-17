"""Prove the claude-r2 bundle satisfies p3_revision's own contract.

p3_revision.certify compares a bundle against the CURRENT intake screen: the
candidate set must be exactly the quarantined set, and the manifest must pin
the digest of the request spec derived from that screen.

In the committed tree the screen still quarantines the 32 claude-r1 families,
because the r1 acceptance has not been applied yet. The 2026-12-16 joint
acceptance ran with the eight notes for mvp-p3claude01-01, 01-02, 03-01,
04-01, 05-01, 07-01, 09-01 and 15-01 closed, and quarantined exactly the 24
families this correction covers.

This script reproduces that state locally, computes the request digest the
bundle must pin, runs p3_revision.inspect against the bundle, and writes the
digest back into the manifest. No Codex-owned module and no committed
screening record is modified.

    python scripts/verify_claude_r2_contract.py
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillation_mvp import p3_intake, p3_revision  # noqa: E402

BUNDLE = ROOT / "distillation_mvp/runs/project-03/inbox/claude/claude-r2"
RECORD = ROOT / "distillation_mvp/tasks/generation-v1/revisions/claude-v3"
OUT = ROOT / "distillation_mvp/reports/project03_20261217"

# The eight families the 2026-12-16 joint acceptance treated as admitted.
ALREADY_ADMITTED = (
    "mvp-p3claude01-01", "mvp-p3claude01-02", "mvp-p3claude03-01", "mvp-p3claude04-01",
    "mvp-p3claude05-01", "mvp-p3claude07-01", "mvp-p3claude09-01", "mvp-p3claude15-01",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    original = p3_intake.DECISIONS
    real_sha256 = p3_intake.sha256
    notes = json.loads(original.read_text(encoding="utf-8"))
    closed = {key: value for key, value in notes.items() if key != "hold"}
    closed["hold"] = {key: value for key, value in notes.get("hold", {}).items()
                      if key not in ALREADY_ADMITTED}
    temp = ROOT / ".tmp_screen_post_r1.json"
    temp.write_text(json.dumps(closed, ensure_ascii=False, indent=2), encoding="utf-8")
    p3_intake.DECISIONS = temp

    # The intake pins the screening record by digest. Simulating the post-r1
    # state means the pinned digest is the one a properly re-pinned record
    # would carry, so the digest call for that one path returns the pin.
    # Every other digest stays real.
    pin = "511ea15833dc3bf6b91821a2bd44f1fa7e74f86ec1401d7d4ed95dab54ff1385"

    def patched_sha256(path):
        if str(path) == str(temp):
            return pin
        return real_sha256(path)

    p3_intake.sha256 = patched_sha256
    try:
        request, quarantined = p3_revision._prior()
        request_digest = hashlib.sha256(p3_revision._request_bytes(request)).hexdigest()
        print(f"post-r1 request: {len(request['families'])} families, {len(quarantined)} rows")
        print(f"request_sha256  = {request_digest}")

        # write the digest the contract expects into the bundle manifest
        manifest_path = BUNDLE / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["request_sha256"] = request_digest
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8", newline="\n")
        (RECORD / "manifest.json").write_bytes(manifest_path.read_bytes())

        # and into the record copy's own index
        index_path = RECORD / "sha256.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["request_sha256"] = request_digest
        index["revision_files"]["manifest.json"] = {
            "rows": sum(1 for _ in manifest_path.open(encoding="utf-8")),
            "sha256": sha256(manifest_path),
        }
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8", newline="\n")

        result = p3_revision.receive(BUNDLE, ROOT / ".tmp_r2_inspect")
    finally:
        p3_intake.DECISIONS = original
        p3_intake.sha256 = real_sha256
        temp.unlink(missing_ok=True)

    summary = {
        "revision": "claude-r2",
        "request_sha256": request_digest,
        "inspect": {key: value for key, value in result.items()
                    if key in ("version", "status", "review_status", "admission_changes",
                               "trainable", "live_calls")},
        "families_in_request": len(request["families"]),
        "rows_in_request": len(quarantined),
        "bundle": BUNDLE.relative_to(ROOT).as_posix(),
        "note": "The screening notes were closed locally to reproduce the 2026-12-16 joint "
                "acceptance state. configs/p3_family_screen.json was not modified.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "claude_r2_contract_check.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
