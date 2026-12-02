"""Compare context inputs on the fixed synthetic roleplay fixtures."""

import copy
import hashlib
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from care_contract import ROOT, dataset_errors, hash_inputs, leakage_audit, protocol, write_json, write_jsonl
from care_metrics import apply_policy, evaluate, fit_policy, fit_temperature
from merge_annotations import merge
from prepare import load_predictions
from run_roleplay import FIXTURES, VOTERS, candidate, read_json, require, run_cli, vote


REPORTS = ROOT.parent / 'reports' / 'local_runs' / 'context_ablation'
FOLD_COUNTS = {'train_gold': 16, 'dev_calibration': 8, 'dev_policy': 6, 'test_hard': 9}
VIEWS = {
    'utterance_only': (False, False),
    'utterance_and_history': (True, False),
    'full_context': (True, True),
}
SEED = 42
REGULARIZATION = 1.0
CONTEXT_FAMILY = 'roleplay-context-short-reply'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def roleplay_folds(cases):
    rows = [candidate(case) for case in cases]
    left = [vote(row, case) for row, case in zip(rows, cases)]
    right = [vote(row, case, corrected='adjudication' in case) for row, case in zip(rows, cases)]
    accepted, pending, stats = merge(rows, left, right, **VOTERS)
    require(stats['records'] == 41 and stats['accepted'] == 40, 'The roleplay fixture set changed')
    require(len(pending) == 1 and
            pending[0]['provenance']['adjudication_reason'] == 'independent_clinical_or_escalation_review_required',
            'The simulated escalation case must remain outside evaluation')
    folds = {
        name: [row for row in accepted if row['partition'] == name]
        for name in FOLD_COUNTS
    }
    require({name: len(fold) for name, fold in folds.items()} == FOLD_COUNTS,
            'The fixed roleplay partitions changed')
    return folds


def project_input(row, keep_history, keep_state):
    projected = copy.deepcopy(row)
    if not keep_history:
        projected['inputs']['history'] = []
        projected['annotation']['evidence'] = [
            evidence for evidence in projected['annotation']['evidence']
            if evidence['field'] == 'user_input'
        ]
    if not keep_state:
        projected['inputs']['context'] = {'stage': 'unknown', 'active_task': None}
    return projected


def classification_report(scores):
    correct = round(scores['accuracy'] * scores['n_class_resolvable'])
    return {
        name: scores[name] for name in (
            'n_class_resolvable', 'accuracy', 'macro_f1', 'per_class', 'confusion_columns',
            'confusion', 'error_counts', 'probability_coverage', 'probability_metrics',
        )
    } | {'correct': correct}


def view_case_trace(folds, projected, raw, routed):
    trace = []
    for name, original_rows in folds.items():
        for original, transformed in zip(original_rows, projected[name]):
            record_id = original['record_id']
            entry = {
                'record_id': record_id,
                'partition': name,
                'family_id': original['grouping']['family_id'],
                'original_input_hash': hash_inputs(original['inputs']),
                'transformed_input_hash': hash_inputs(transformed['inputs']),
            }
            prediction = raw.get(record_id)
            if prediction is not None:
                entry['raw_prediction'] = prediction['prediction']
                entry['raw_probabilities'] = prediction['probabilities']
            decision = routed.get(record_id)
            if decision is not None:
                annotation = original['annotation']
                reference_intent = annotation['primary_intent']
                reference_action = annotation['policy_action']
                entry.update(
                    utterance=original['inputs']['user_input'],
                    reference_intent=reference_intent,
                    reference_action=reference_action,
                    calibrated_probabilities=decision['probabilities'],
                    calibrated_prediction=decision['prediction'],
                    action=decision['action'],
                    reason_code=decision['reason_code'],
                    workflow_match=(decision['action'] == reference_action
                                    and (reference_action != 'ROUTE'
                                         or decision['prediction'] == reference_intent)),
                )
            trace.append(entry)
    return trace


def compare_view(tmp, folds, keep_history, keep_state):
    projected = {
        name: [project_input(row, keep_history, keep_state) for row in rows]
        for name, rows in folds.items()
    }
    train = projected['train_gold']
    evaluation = projected['dev_calibration'] + projected['dev_policy'] + projected['test_hard']
    require(not dataset_errors(train + evaluation), 'A projected input failed the data contract')
    require(not leakage_audit(train + evaluation), 'A projected input leaked across folds')
    train_path, evaluation_path, predictions_path = (
        tmp / 'train.fixture.jsonl', tmp / 'evaluation.fixture.jsonl', tmp / 'predictions.fixture.jsonl',
    )
    write_jsonl(train_path, train)
    write_jsonl(evaluation_path, evaluation)
    run_cli('baseline_tfidf.py', '--train', train_path, '--evaluate', evaluation_path,
            '--output', predictions_path, '--view', 'full_context', '--seed', SEED,
            '--regularization-c', REGULARIZATION)
    all_predictions = load_predictions(predictions_path, evaluation)
    require(set(all_predictions) == {row['record_id'] for row in evaluation},
            'The baseline did not emit every projected input')

    predictions = {
        name: {row['record_id']: all_predictions[row['record_id']] for row in rows}
        for name, rows in projected.items() if name != 'train_gold'
    }
    calibration = fit_temperature(projected['dev_calibration'], predictions['dev_calibration'])
    model_ids = {prediction['model_run_id'] for prediction in all_predictions.values()}
    require(model_ids == {calibration['model_run_id']}, 'A view used multiple fitted checkpoints')
    policy = fit_policy(projected['dev_policy'], predictions['dev_policy'],
                        calibration['temperature'], protocol()['policy_threshold_fitting'])
    policy['model_run_id'] = calibration['model_run_id']
    test = projected['test_hard']
    raw = evaluate(test, predictions['test_hard'])
    routed = {item['record_id']: item for item in apply_policy(
        test, predictions['test_hard'], calibration, policy,
    )}
    scores = evaluate(test, routed)
    require(raw['n_class_resolvable'] == 8 and scores['n_records'] == 9 and scores['n_unresolved_primary'] == 1,
            'Expected eight known classes and one action-only test fixture')
    require(scores['safety_sensitivity'] is None and scores['over_escalation_rate'] is None,
            'This diagnostic must not produce clinical metrics')

    trace = view_case_trace(folds, projected, all_predictions, routed)
    context_cases = [entry for entry in trace if entry['family_id'] == CONTEXT_FAMILY]
    require(len(context_cases) == 3 and len({case['utterance'] for case in context_cases}) == 1,
            'The fixed three-case context contrast is missing')
    if not keep_history and not keep_state:
        require(len({case['transformed_input_hash'] for case in context_cases}) == 1,
                'The utterance-only view must hide all context from the contrast examples')
    return {
        'keeps_history': keep_history,
        'keeps_runtime_state': keep_state,
        'model_run_id': calibration['model_run_id'],
        'calibration': calibration,
        'policy_development_n': policy['n'],
        'selected_policy': policy['selected'],
        'raw_classification': classification_report(raw),
        'calibrated_routing': scores,
        'action_counts': dict(Counter(item['action'] for item in routed.values())),
        'context_contrast': context_cases,
    }, trace


def main():
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    fixture_hash = sha256(FIXTURES)
    folds = roleplay_folds(read_json(FIXTURES))
    results, trace = {}, {}
    with TemporaryDirectory(prefix='care-context-ablation-') as scratch:
        for name, (keep_history, keep_state) in VIEWS.items():
            results[name], trace[name] = compare_view(Path(scratch) / name, folds, keep_history, keep_state)

    require(sha256(FIXTURES) == fixture_hash, 'The bundled fixture inputs changed during the diagnostic')
    require(all(row['original_input_hash'] == row['transformed_input_hash'] for row in trace['full_context']),
            'Full context must retain the original roleplay inputs')
    code_paths = [
        ROOT / name for name in ('baseline_tfidf.py', 'care_contract.py', 'care_metrics.py',
                                 'merge_annotations.py', 'prepare.py', 'run_roleplay.py',
                                 'run_context_ablation.py', 'config/protocol.v1.yaml')
    ]
    output = REPORTS / run_id
    write_json(output / 'view_trace.json', {'scope': 'synthetic_roleplay_only', 'views': trace})
    write_json(output / 'summary.json', {
        'scope': 'synthetic_roleplay_only',
        'run_id': run_id,
        'fixture_sha256': fixture_hash,
        'fixture_counts': {'bundled': 41, 'scored_partitions': FOLD_COUNTS,
                           'unassigned_not_scored': 1, 'pending_escalation_not_scored': 1},
        'actual_human_gold_added': 0,
        'actual_clinical_signoffs_added': 0,
        'external_api_calls': 0,
        'limitations': [
            'Previously exercised synthetic test cases, used here for descriptive diagnostics.',
            'The full view receives a fixture-provided runtime stage and active task.',
            'One fixed fit per view; no significance, seed stability, or clinical performance claims.',
        ],
        'model': {'name': 'character_tfidf_logistic_regression', 'seed': SEED, 'regularization_c': REGULARIZATION,
                  'serialization': 'same full_context JSON keys; absent features masked consistently'},
        'environment': {'python': sys.version.split()[0],
                        **{package: version(package) for package in ('numpy', 'scipy', 'scikit-learn', 'jsonschema', 'PyYAML')}},
        'source_sha256': {path.relative_to(ROOT).as_posix(): sha256(path) for path in code_paths},
        'views': results,
        'record_trace': 'view_trace.json',
    })
    print(f'Completed {len(results)} synthetic input views. Summary: {output / "summary.json"}')


if __name__ == '__main__':
    main()
