"""Record the offline verification evidence for a session under a new run id.

Runs the two offline suites and the data validation, then writes a manifest that
states exactly what passed. It never calls a teacher, never trains, and never
touches the network. Historical reports are preserved; this writes a new run
directory instead of overwriting them.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
RUNS = REPO / 'reports' / 'local_runs'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(command, cwd):
    completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                               encoding='utf-8', errors='replace')
    tail = [line for line in (completed.stdout or '').splitlines() if line.strip()][-4:]
    return {
        'command': ' '.join(command),
        'cwd': str(Path(cwd).relative_to(REPO)) if str(cwd).startswith(str(REPO)) else str(cwd),
        'returncode': completed.returncode,
        'summary_lines': tail,
        'passed': completed.returncode == 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    parser.add_argument('--label', default='nayang-prep')
    args = parser.parse_args()

    output = RUNS / f'{args.run_id}-{args.label}'
    output.mkdir(parents=True, exist_ok=True)

    validation_path = output / 'current_data_validation.json'
    steps = [
        run([sys.executable, '-B', '-m', 'unittest', '-v', 'test_pipeline.py'], REPO),
        run([sys.executable, '-B', '-m', 'unittest', '-v', 'test_preparation.py'], ROOT),
        run([sys.executable, '-B', 'prepare.py', 'validate',
             '--input', 'data/candidates.canonical.jsonl',
             '--output', str(validation_path)], ROOT),
    ]

    validation = json.loads(validation_path.read_text(encoding='utf-8')) if validation_path.exists() else None
    manifest = {
        'scope': 'offline_verification_only',
        'run_id': args.run_id,
        'label': args.label,
        'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
        'external_api_calls': 0,
        'training_runs_started': 0,
        'model_weights_loaded': 0,
        'checks': steps,
        'checks_passed': sum(1 for step in steps if step['passed']),
        'checks_total': len(steps),
        'data_validation': validation,
        'environment': {
            'python': sys.version.split()[0],
            'platform': platform.platform(),
            'packages': {name: version(name) for name in
                         ('numpy', 'scipy', 'scikit-learn', 'jsonschema', 'PyYAML')},
        },
        'input_file_sha256': {
            'data/candidates.canonical.jsonl': sha256(ROOT / 'data' / 'candidates.canonical.jsonl'),
            'data/annotation_nayang.v1.jsonl': sha256(ROOT / 'data' / 'annotation_nayang.v1.jsonl'),
            'data/annotation_you.v1.jsonl': sha256(ROOT / 'data' / 'annotation_you.v1.jsonl'),
        },
        'scope_note': 'software checks only; passing them is not a clinical or model-performance result',
    }
    (output / 'offline_check_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'checks_passed': manifest['checks_passed'],
                      'checks_total': manifest['checks_total'],
                      'output': str(output / 'offline_check_manifest.json')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
