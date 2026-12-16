"""Build and test a local code overlay against the public CLN_jev input revision.

Use --current --reference <replay directory> --output <new directory> for the
training-only replay. The original --output command retains the legacy audit.
Only a newly created temporary copy receives the overlay.
"""

import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

BASE = "9d54261f4e50a478345a3f91b64fbc5d87de3b56"
CURRENT_BASE = "fba0e470146004e363dae7076804eeaeb101a67d"
REVISION = "b1aa8c920c5022b64df19d213756566514be8321"
ROOT = Path(__file__).resolve().parents[1]
MVP = Path("distillation_mvp")
REPORT = MVP / "reports/project03_20261215"
ENGINEERING = REPORT / "engineering"
# Deliberately list every artifact. No live ledger, human annotations, credentials,
# trained weights, evaluation text or private evidence in the overlay.
COMMON_FILES = [
    "train_qlora.py", "scripts/verify_project03_release.py", "scripts/audit_data_quality.py",
    "scripts/build_gpt_blind_review_sheet.py", "scripts/check_claude_tranche1.py",
    *(f"distillation_mvp/{name}.py" for name in (
        "project03", "p3_guard", "p3_audit", "p3_packets", "p3_providers", "p3_consensus", "p3_dataset",
        "p3_intake", "p3_jev", "p3_experiments", "p3_blind", "p3_offline",
        "teacher", "validate", "model_loading", "compare_runs", "evaluate")),
    *(f"distillation_mvp/tests/test_{name}.py" for name in (
        "project03", "p3_providers", "p3_dataset", "p3_intake", "p3_jev", "p3_experiments", "p3_blind",
        "training", "compare_runs")),
    *(f"distillation_mvp/configs/{name}.json" for name in ("p3_exclusions", "p3_family_screen", "project03_4b")),
    "distillation_mvp/tasks/README.md",
    *(f"distillation_mvp/tasks/generation-v1/{name}" for name in ("gpt.jsonl", "claude.jsonl", "policy.json")),
]
FILES = [
    *COMMON_FILES,
    "docs/PROJECT03_EXPERIMENTS.txt", "docs/PROJECT03_OFFLINE.md",
    *(f"distillation_mvp/tasks/generation-v1/output/claude/{name}" for name in (
        "quality-part2.json", "review_queue-part2.jsonl", "train-v1-part2.jsonl")),
    (REPORT / "dev_v2_scenario_matrix.json").as_posix(), (REPORT / "gpt_tranche_cross_review.jsonl").as_posix(),
    (ENGINEERING / "B.agent_review.jsonl").as_posix(),
]

# Pass individual pathspecs to git archive. Even the in-memory archive must
# exclude frozen text, development examples, the mixed pool and live ledgers.
TASKS = "distillation_mvp/tasks/generation-v1"
BASE_FILES = [
    ".gitattributes", "intent_lab.py", "config/policy.json",
    *(f"distillation_mvp/{name}" for name in (
        "contract.py", "dataset.py", "training_runtime.py", "policy.json", "scenario_matrix.json",
        "data/E1/train.jsonl", "data/E1/manifest.json", "eval/manifest.json")),
    (REPORT / "dev_v2_scenario_matrix.json").as_posix(),
    *(f"{TASKS}/output/{side}/{name}" for side in ("claude", "gpt")
      for name in ("quality.json", "review_queue.jsonl", "train-v1-part1.jsonl", "hold/incomplete.jsonl")),
    *(f"{TASKS}/output/claude/{name}" for name in (
        "clarify.jsonl", "high_risk.jsonl", "quality-part2.json", "review_queue-part2.jsonl", "train-v1-part2.jsonl")),
    *(f"{TASKS}/supplements/gpt/{name}" for name in (
        "quality-part2.json", "review_queue-108.jsonl", "review_queue-part2.jsonl", "train-v1-part2.jsonl")),
]
REVISION_FILES = [
    "scripts/__init__.py",
    (REPORT / "dev_v2_scenario_matrix_r2.json").as_posix(),
    *(f"{TASKS}/revisions/claude-v2/{name}" for name in (
        "changes.jsonl", "diff.md", "handoff_to_codex.md", "manifest.json", "provenance.json",
        "review_queue.jsonl", "revision_log.jsonl", "sha256.json", "train-v1.jsonl")),
]
CURRENT_FILES = [
    *COMMON_FILES, *REVISION_FILES, "docs/PROJECT03_JOINT.md",
    "distillation_mvp/p3_dev_v2.py", "distillation_mvp/p3_revision.py",
    "distillation_mvp/configs/claude_r1_review.jsonl", "distillation_mvp/configs/claude_r1_receipt.json",
    *(f"distillation_mvp/tests/test_p3_{name}.py" for name in ("blind_issue", "dev_v2", "revision")),
]
CPU_TESTS = ("intake", "revision", "blind", "blind_issue", "jev", "dev_v2", "experiments", "providers")
REPLAY = "distillation_mvp/runs/project-03/replay"


def pack(output, files=FILES, *, pinned=None):
    contents = {}
    with ZipFile(output / "offline-overlay.zip", "x") as archive:
        for name in sorted(files):
            path = ROOT / name
            if path.resolve() != path or name in contents:
                raise ValueError(f"unexpected file: {name}")
            data = path.read_bytes()
            if data.startswith(b"%TSD") or b"\x00" in data:
                raise ValueError(f"protected file cannot be included: {name}")
            if pinned and name in pinned and data != pinned[name]:
                raise ValueError(f"working copy differs from {REVISION}: {name}")
            data.decode("utf-8")
            info = ZipInfo(name)
            info.create_system = 3  # Keep the overlay's ZIP metadata identical on Windows and Linux.
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
            contents[name] = sha256(data).hexdigest()
    return contents


def run_python(root, log, report, *argv):
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG")
           if key in os.environ}
    env.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    args = [sys.executable, "-B", "-S", "-X", "utf8", *map(str, argv)]
    display = "python " + " ".join(args[1:])
    print(display, file=log, flush=True)
    result = subprocess.run(args, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    text = result.stdout.decode("utf-8").replace("\r\n", "\n")
    print(text, file=log, flush=True)
    report["commands"].append({"command": display, "exit": result.returncode})
    if result.returncode:
        raise RuntimeError(display + "\n" + text[-1200:])


def git_files(commit, paths):
    # Partial clones must fail on missing objects instead of fetching them.
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0")
    raw = subprocess.check_output(
        ["git", "-c", "core.autocrlf=false", "archive", "--format=zip", commit, "--", *paths],
        cwd=ROOT, env=env)
    with ZipFile(io.BytesIO(raw)) as archive:
        if sorted(f.filename for f in archive.infolist() if not f.is_dir()) != sorted(paths):
            raise ValueError(f"unexpected inventory in {commit}")
        return {name: archive.read(name) for name in paths}


def compare_replays(clean, reference, report):
    def read_file(folder, name):
        path = folder / name
        if (not path.is_relative_to(folder) or path.resolve() != path
                or path.relative_to(folder).as_posix() != name or "\\" in name or ":" in name):
            raise ValueError(f"invalid replay path: {name}")
        return path.read_bytes()

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key in replay.json")
        return result

    reference = reference.resolve(strict=True)
    source = read_file(reference, "replay.json")
    expected = json.loads(source, object_pairs_hook=unique)
    replay = json.loads(read_file(clean, "replay.json"), object_pairs_hook=unique)
    report["reference_replay_sha256"] = sha256(source).hexdigest()
    report["replay"] = replay
    if (replay["live_calls"] or replay["mock_replay"] or replay["mock_first"] != replay["admitted_offline"]
            or replay.get("gpu_runs") or replay.get("trainable_additions")):
        raise ValueError("offline replay inconsistency")
    if any(not item["sha256"] or not isinstance(item["sha256"], dict) for item in (expected, replay)):
        raise ValueError("invalid replay artifact inventory")
    if expected["sha256"].keys() != replay["sha256"].keys():
        raise ValueError("replay artifact inventory differs from reference")
    matched = []
    for name, digest in sorted(replay["sha256"].items()):
        if (expected["sha256"][name] != digest or sha256(read_file(clean, name)).hexdigest() != digest
                or sha256(read_file(reference, name)).hexdigest() != digest):
            raise ValueError(f"replay digest mismatch: {name}")
        matched.append(name)
    if expected != replay:
        raise ValueError("replay summary differs from reference")
    report["matched_artifacts"] = matched


def verify_current(output, reference):
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "offline-overlay.zip"
    report = {"base": CURRENT_BASE, "revision": REVISION, "python": sys.version, "commands": [],
              "verified": False}
    with (output / "clean.log").open("x", encoding="utf-8", newline="\n") as log:
        try:
            base = git_files(CURRENT_BASE, BASE_FILES)
            if b"* -text" not in base[".gitattributes"].splitlines():
                raise ValueError("base does not preserve raw file bytes")
            report["base_files"] = {name: sha256(blob).hexdigest() for name, blob in base.items()}
            files = pack(output, CURRENT_FILES, pinned=git_files(REVISION, REVISION_FILES))
            report["files"] = files
            report["overlay_sha256"] = sha256(archive.read_bytes()).hexdigest()
            with TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                for name, blob in base.items():
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(blob)
                with ZipFile(archive) as zf:
                    if sorted(zf.namelist()) != sorted(files) or files.keys() & base.keys():
                        raise ValueError("unexpected overlay inventory")
                    zf.extractall(root)
                for name, digest in {**report["base_files"], **files}.items():
                    if sha256((root / name).read_bytes()).hexdigest() != digest:
                        raise ValueError(f"clean copy differs: {name}")
                run_python(root, log, report, "-m", "distillation_mvp.p3_offline", "--current", "--output", REPLAY)
                run_python(root, log, report, "-m", "distillation_mvp.p3_jev", "verify",
                           "--input", REPLAY + "/intake/admitted.jsonl", "--plan", REPLAY + "/jev")
                run_python(root, log, report, "-m", "unittest", "-v",
                           *(f"distillation_mvp.tests.test_p3_{name}" for name in CPU_TESTS))
                compare_replays(root / REPLAY, reference, report)
            report["verified"] = True
        except Exception as exc:
            print(str(exc), file=log)
            raise
        finally:
            (output / "release.json").write_bytes((json.dumps(report, indent=2) + "\n").encode("utf8"))
    print("Verified", len(files), "overlay files and", len(report["matched_artifacts"]), "reconstructed artifacts")


def verify(output):
    output.mkdir(parents=True, exist_ok=False)
    contents = pack(output)
    archive = output / "offline-overlay.zip"
    report = {"base": BASE, "overlay_sha256": sha256(archive.read_bytes()).hexdigest(),
              "files": contents, "python": sys.version, "commands": []}
    with TemporaryDirectory() as tmp, (output / "clean.log").open("x", encoding="utf-8") as log:
        root = Path(tmp)
        # Extract required tracked inputs from the base commit, never the working tree.
        paths = ["distillation_mvp", "train_qlora.py", "intent_lab.py", "config/policy.json", "reports/jev_seed.jsonl", "reports/jev_context_v0.2.jsonl"]
        raw = subprocess.check_output(["git", "archive", "--format=zip", BASE, *paths], cwd=ROOT)
        with ZipFile(io.BytesIO(raw)) as base:
            base.extractall(root)
        with ZipFile(archive) as zf:
            zf.extractall(root)
        for name, digest in contents.items():
            if sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"overlay mismatch: {name}")

        def run(*argv):
            run_python(root, log, report, *argv)

        run("-m", "distillation_mvp.project03", "--help")
        run("-m", "distillation_mvp.p3_audit", "--output", "owner-check.json")
        run("-m", "unittest", "discover", "-s", "distillation_mvp/tests", "-v")
        run("-m", "unittest", "-v", "distillation_mvp.test_dataset", "distillation_mvp.test_validate")
        # Isolate the operational replay from the mixed pool, dev and all evaluation text.
        # The temporary owner audit has already checked these files.
        root = Path(tmp) / "training-only"
        with ZipFile(io.BytesIO(raw)) as base:
            for name in base.namelist():
                if (name.startswith("distillation_mvp/tasks/") or name.endswith(".py")
                        or name in {"config/policy.json", "distillation_mvp/data/E1/train.jsonl",
                                    "distillation_mvp/data/E1/manifest.json", "distillation_mvp/policy.json",
                                    "distillation_mvp/eval/manifest.json", "distillation_mvp/scenario_matrix.json"}):
                    base.extract(name, root)
        with ZipFile(archive) as zf:
            zf.extractall(root)
        run("-m", "distillation_mvp.p3_offline", "--output", "replay", "--b-results",
            ENGINEERING / "B.agent_review.jsonl")
        run("-m", "distillation_mvp.p3_jev", "verify", "--input", "replay/intake/admitted.jsonl",
            "--plan", "replay/jev")
        run("scripts/audit_data_quality.py", "--scope", "joint")
        run("scripts/check_claude_tranche1.py")
        replay = json.loads((root / "replay/replay.json").read_text(encoding="utf8"))
        report["replay"] = replay
        if replay["live_calls"] or replay["mock_replay"] or replay["mock_first"] != replay["admitted_offline"]:
            raise ValueError("offline replay inconsistency")
        compared = []
        for rel, digest in replay["sha256"].items():
            if rel == "experiments.json":
                continue  # The workstation report includes extra checkpoint inventory.
            path = ROOT / (MVP / "tasks/generation-v1" if rel.startswith("cards/") else ENGINEERING)
            path /= rel.removeprefix("cards/")
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"clean reproduction differs from workstation: {rel}")
            compared.append(rel)
        report["matched_artifacts"] = compared
    (output / "release.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Verified", len(contents), "overlay files and", len(compared), "reconstructed artifacts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--current", action="store_true", help="training-only clean replay against the current base")
    parser.add_argument("--reference", type=Path, help="workstation replay directory containing replay.json")
    args = parser.parse_args()
    if args.current != (args.reference is not None):
        parser.error("--current and --reference are required together")
    if args.current:
        verify_current(args.output, args.reference)
    else:
        verify(args.output)
