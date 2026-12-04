"""Run the first gold-label CPU baseline end to end and record it.

This is a first measurement on the frozen approved label set, not the
protocol's full research study: 156 approved records cannot reach the
protocol's 2,000/600 budget. Every denominator travels with the result.

The chain is the one the protocol prescribes: fit the lexical baseline on the
training fold, fit a temperature on the calibration fold, select the routing
threshold on the policy fold, then score the held-out fold once.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

from care_contract import read_jsonl, write_json

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(command):
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                               encoding='utf-8', errors='replace')
    if completed.returncode != 0:
        raise SystemExit(f'{" ".join(command)}\n{completed.stdout}\n{completed.stderr}')
    return completed.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='../reports/local_runs/20261204-nayang-review/gold_baseline')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--regularization-c', type=float, default=1.0)
    parser.add_argument('--view', default='full_context')
    args = parser.parse_args()

    out = (ROOT / args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    splits = ROOT / 'data' / 'splits'

    produced = {}
    for fold in ('dev_calibration', 'dev_policy', 'test_iid'):
        raw = out / f'{fold}_raw.jsonl'
        run([sys.executable, '-B', 'baseline_tfidf.py',
             '--train', str(splits / 'train_gold.jsonl'),
             '--evaluate', str(splits / f'{fold}.jsonl'),
             '--output', str(raw), '--view', args.view,
             '--seed', str(args.seed), '--regularization-c', str(args.regularization_c)])
        produced[f'{fold}_raw'] = raw

    temperature = out / 'temperature.json'
    run([sys.executable, '-B', 'prepare.py', 'calibrate',
         '--gold', str(splits / 'dev_calibration.jsonl'),
         '--predictions', str(produced['dev_calibration_raw']),
         '--output', str(temperature)])

    policy = out / 'policy.json'
    run([sys.executable, '-B', 'prepare.py', 'fit-policy',
         '--gold', str(splits / 'dev_policy.jsonl'),
         '--predictions', str(produced['dev_policy_raw']),
         '--calibration', str(temperature), '--output', str(policy)])

    test_policy = out / 'test_iid_policy.jsonl'
    run([sys.executable, '-B', 'prepare.py', 'apply-policy',
         '--input', str(splits / 'test_iid.jsonl'),
         '--predictions', str(produced['test_iid_raw']),
         '--calibration', str(temperature), '--policy', str(policy),
         '--output', str(test_policy)])

    metrics_path = out / 'test_iid_metrics.json'
    run([sys.executable, '-B', 'prepare.py', 'evaluate',
         '--gold', str(splits / 'test_iid.jsonl'),
         '--predictions', str(test_policy), '--output', str(metrics_path)])

    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    temperature_values = json.loads(temperature.read_text(encoding='utf-8'))
    policy_values = json.loads(policy.read_text(encoding='utf-8'))
    freeze = json.loads((ROOT / 'reports' / 'split_freeze.v1.json').read_text(encoding='utf-8'))

    report = {
        'scope': 'first_gold_label_cpu_baseline',
        'status': 'research_candidate_not_deployment_approval',
        'model': {
            'name': 'char_tfidf_logistic_regression',
            'view': args.view,
            'seed': args.seed,
            'regularization_c': args.regularization_c,
            'model_run_id': temperature_values['model_run_id'],
        },
        'folds': {fold: {'records': values['records'],
                          'class_counts': values['class_counts'],
                          'sha256': values['sha256']}
                  for fold, values in freeze['folds'].items()},
        'denominators': {
            'train_gold': freeze['folds']['train_gold']['records'],
            'dev_calibration': temperature_values['calibration_n'],
            'dev_policy': policy_values['n'],
            'test_iid': metrics['n_records'],
            'test_class_resolvable': metrics['n_class_resolvable'],
            'note': '所有指标分母以本节为准。协议规模为 2,000/600，本轮远小于此。',
        },
        'calibration': {
            'temperature': temperature_values['temperature'],
            'nll_before': temperature_values['nll_before'],
            'nll_after': temperature_values['nll_after'],
            'scope': temperature_values['scope'],
        },
        'policy': {
            'selected': policy_values['selected'],
            'clinical_utility_approved': policy_values['clinical_utility_approved'],
        },
        'held_out_metrics': {
            'accuracy': metrics['accuracy'],
            'macro_f1': metrics['macro_f1'],
            'per_class_f1': {label: values['f1'] for label, values in metrics['per_class'].items()},
            'action_accuracy': metrics['action_accuracy'],
            'workflow_activation_accuracy': metrics['workflow_activation_accuracy'],
            'route_accuracy_conditional_on_route': metrics['route_accuracy_conditional_on_route'],
            'probability_metrics': {
                key: metrics['probability_metrics'][key]
                for key in ('n', 'nll', 'brier', 'ece', 'aurc', 'probability_coverage')
                if key in metrics['probability_metrics']
            },
            'risk_at_coverage': metrics['probability_metrics']['risk_at_coverage'],
            'error_counts': metrics['error_counts'],
        },
        'safety_metrics': {
            'safety_sensitivity': metrics['safety_sensitivity'],
            'over_escalation_rate': metrics['over_escalation_rate'],
            'clinician_reviewed_risk_positive_n': metrics['clinician_reviewed_risk_positive_n'],
            'clinician_reviewed_risk_negative_n': metrics['clinician_reviewed_risk_negative_n'],
            'note': '本轮没有经审核的临床安全金标，安全指标为空而不是零。',
        },
        'label_provenance': freeze['label_set_provenance'],
        'deviation_from_protocol': freeze['deviation_from_protocol'],
        'artifacts_sha256': {
            path.name: sha256(path)
            for path in sorted(out.iterdir()) if path.is_file()
        },
        'not_claimed': [
            '不是协议规模的评测结果',
            '不是模型优劣结论',
            '不是临床验证',
            '不是外院或时间外测结果',
            '不是安全结论',
            '教师未参与本轮任何标注或评分',
        ],
    }
    write_json(out / 'baseline_summary.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
