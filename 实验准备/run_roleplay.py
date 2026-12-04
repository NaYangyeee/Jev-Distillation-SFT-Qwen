"""Exercise the research workflow using only bundled synthetic fixtures."""

import copy
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from care_contract import LABELS, ROOT, hash_inputs, leakage_audit, read_jsonl, validate_record, write_json, write_jsonl
from care_metrics import apply_policy, evaluate
from merge_annotations import merge


FIXTURES = ROOT / 'roleplay' / 'scenarios.json'
REPORTS = ROOT.parent / 'reports' / 'local_runs' / 'roleplay'
VOTERS = {'left_name': 'scripted_role_a', 'right_name': 'scripted_role_b', 'synthetic_fixture': True}
BASELINE_FOLDS = ('dev_calibration', 'dev_policy', 'test_hard')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def candidate(case):
    history = [{'role': 'assistant', 'content': case['history']}] if case.get('history') else []
    case_id = f'roleplay-{case["id"]}'
    family = f'roleplay-{case.get("family", case["id"])}'
    return {
        'record_id': case_id,
        'policy_version': 'care-prep-v1',
        'partition': case['partition'],
        'grouping': {
            'family_id': family, 'session_group_id': case_id, 'patient_group_id': None,
            'site_id': None, 'occurred_at': None, 'generator_seed_group_id': None,
            'semantic_cluster_id': None,
        },
        'source': {
            'kind': 'assistant_synthetic', 'rights_status': 'synthetic_no_patient_source',
            'external_transfer_authorized': False,
        },
        'inputs': {
            'user_input': case['utterance'], 'history': history,
            'context': {'stage': case.get('stage', 'unknown'), 'active_task': case.get('active_task')},
        },
        'annotation': {
            'primary_intent': None, 'secondary_intents': [], 'acceptable_intents': [],
            'needs_clarification': None, 'policy_action': None, 'risk_trigger': None,
            'risk_review_status': 'not_assessed', 'review_status': 'pending',
            'annotators': [], 'evidence': [],
        },
        'teacher_outputs': [],
        'provenance': {'scope': 'synthetic_roleplay_only'},
    }


def vote(row, case, *, alternate=False, corrected=False):
    intent = case.get('alternate_intent', case['intent']) if alternate else case['intent']
    fragment = case['evidence']
    start = row['inputs']['user_input'].index(fragment)
    evidence = [{'field': 'user_input', 'start': start, 'end': start + len(fragment), 'text': fragment}]
    if case.get('history'):
        previous = case['history']
        evidence.append({'field': 'history.0.content', 'start': 0, 'end': len(previous), 'text': previous})
    annotation = {
        **row['annotation'],
        'primary_intent': intent,
        'secondary_intents': case.get('secondary', []),
        'acceptable_intents': [intent] if intent else [],
        'needs_clarification': case['action'] == 'CLARIFY',
        'policy_action': case['action'],
        'risk_trigger': True if case['action'] == 'ESCALATE' else None,
        'evidence': evidence,
    }
    validate_record({**row, 'annotation': annotation})
    return {
        'record_id': row['record_id'], 'policy_version': row['policy_version'],
        'inputs': row['inputs'], 'input_hash': hash_inputs(row['inputs']),
        'annotation': annotation, 'comment': case['adjudication'] if corrected else '脚本演练票',
    }


def run_cli(script, *arguments):
    subprocess.run([sys.executable, '-B', script, *map(str, arguments)], cwd=ROOT, check=True)


def run_baseline(tmp, rows, accepted):
    fixture_path = tmp / 'all_candidates.fixture.jsonl'
    validation_path = tmp / 'validation.json'
    write_jsonl(fixture_path, rows)
    run_cli('prepare.py', 'validate', '--input', fixture_path, '--output', validation_path)

    partitions = {name: [r for r in accepted if r['partition'] == name]
                  for name in ('train_gold', *BASELINE_FOLDS)}
    require(all(partitions.values()), 'All baseline folds need accepted fixtures')
    require(not leakage_audit(accepted), 'Accepted fixtures cross a split boundary')
    train_path = tmp / 'train.fixture.jsonl'
    write_jsonl(train_path, partitions['train_gold'])
    data, predictions = {}, {}
    for fold in BASELINE_FOLDS:
        data[fold] = tmp / f'{fold}.fixture.jsonl'
        predictions[fold] = tmp / f'{fold}.predictions.jsonl'
        write_jsonl(data[fold], partitions[fold])
        run_cli('baseline_tfidf.py', '--train', train_path, '--evaluate', data[fold], '--output', predictions[fold])

    calibration, policy = tmp / 'calibration.json', tmp / 'policy.json'
    run_cli('prepare.py', 'calibrate', '--gold', data['dev_calibration'],
            '--predictions', predictions['dev_calibration'], '--output', calibration)
    run_cli('prepare.py', 'fit-policy', '--gold', data['dev_policy'],
            '--predictions', predictions['dev_policy'], '--calibration', calibration, '--output', policy)
    test = 'test_hard'
    applied, scores = tmp / 'routed.jsonl', tmp / 'metrics.json'
    run_cli('prepare.py', 'apply-policy', '--input', data[test], '--predictions', predictions[test],
            '--calibration', calibration, '--policy', policy, '--output', applied)
    run_cli('prepare.py', 'evaluate', '--gold', data[test], '--predictions', applied, '--output', scores)
    routed = {r['record_id']: r for r in read_jsonl(applied)}
    metrics = read_json(scores)
    require(len(routed) == metrics['n_records'] == len(partitions[test]), 'Fixture scoring lost test rows')
    require(metrics['n_unresolved_primary'] >= 1, 'Test needs a clarification-only fixture')
    require(metrics['safety_sensitivity'] is None and metrics['over_escalation_rate'] is None,
            'Clinical metrics must stay unset during roleplay')
    return {
        'model': 'character_tfidf_logistic_regression',
        'model_run_id': read_json(calibration)['model_run_id'],
        'partition_counts': {name: len(records) for name, records in partitions.items()},
        'calibration': read_json(calibration),
        'thresholds': read_json(policy)['selected'], 'metrics': metrics,
        'actual_actions': dict(Counter(p.get('action', 'ERROR') for p in routed.values())),
    }, routed, read_json(validation_path)


def verify_policy_paths(escalation_row, workflow_event, other_row, clarify_row):
    model_id = 'scripted-probability-fixture'
    calibration = {'model_run_id': model_id, 'label_order': LABELS, 'temperature': 1.0}
    policy = {'model_run_id': model_id, 'selected': {'threshold': .8, 'margin': .2}}

    def run(row, probabilities, safety=False):
        ident = row['record_id']
        prediction = {
            'record_id': ident, 'input_hash': hash_inputs(row['inputs']), 'model_run_id': model_id,
            'prediction': max(probabilities, key=probabilities.get), 'probabilities': probabilities,
            'independent_safety_flag': safety, 'safety_policy_version': 'roleplay-test-signal-v1',
        }
        return apply_policy([row], {ident: prediction}, calibration, policy)[0]

    confident_info = dict(zip(LABELS, [.01, .01, .97, .01]))
    escalated = run(escalation_row, confident_info, workflow_event)
    control = run(escalation_row, confident_info)
    out_of_scope = run(other_row, dict(zip(LABELS, [.01, .01, .01, .97])))
    uncertain = run(clarify_row, dict.fromkeys(LABELS, .25))
    missing = apply_policy([other_row], {}, calibration, policy)[0]

    require(escalated['action'] == 'ESCALATE' and escalated['prediction'] == 'info',
            'Independent escalation must override high-confidence routing')
    require(control['action'] == 'ROUTE' and control['handler'] == 'info', 'No-event control must route')
    require(out_of_scope['action'] == 'ROUTE' and out_of_scope['handler'] == 'scope_refusal',
            'Other must route to the scope handler')
    require(uncertain['action'] == 'CLARIFY', 'Uncertainty must produce clarification')
    require(missing.get('error') == 'MISSING_OR_INVALID_PREDICTION' and 'action' not in missing,
            'Missing prediction must stay an error')
    missing_metrics = evaluate([other_row], {other_row['record_id']: missing})
    require(missing_metrics['error_counts'] == {'dependency_error': 1} and missing_metrics['accuracy'] == 0,
            'Dependency errors must remain in the classification denominator')
    return {
        'external_simulated_event': workflow_event, 'same_input_with_event': escalated['action'],
        'same_input_without_event': control['action'], 'other_handler': out_of_scope['handler'],
        'uncertainty_action': uncertain['action'], 'missing_prediction': missing['error'],
    }


def main():
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    cases = read_json(FIXTURES)
    rows = [candidate(case) for case in cases]
    paired = list(zip(rows, cases))
    left = [vote(row, case) for row, case in paired]
    right = [vote(row, case, alternate=True) for row, case in paired]
    _, first_pending, first_stats = merge(rows, left, right, **VOTERS)
    disputed = {r['record_id'] for r in first_pending
                if r['provenance']['adjudication_reason'] == 'incomplete_or_disagreement'}
    resolved = {row['record_id']: case['adjudication'] for row, case in paired if 'adjudication' in case}
    require(disputed == set(resolved) and bool(disputed), 'Every intended dispute must enter adjudication')
    reviewed_right = [vote(row, case, corrected=True) if row['record_id'] in resolved else original
                      for (row, case), original in zip(paired, right)]
    accepted, pending, second_stats = merge(rows, left, reviewed_right, **VOTERS)
    require(set(resolved) <= {row['record_id'] for row in accepted}, 'Corrected vote did not resolve dispute')
    require(len(pending) == 1, 'Expected exactly one escalation to remain pending')
    escalation = pending[0]
    require(escalation['provenance']['adjudication_reason'] == 'independent_clinical_or_escalation_review_required'
            and escalation['annotation']['risk_review_status'] == 'not_assessed',
            'Simulated escalation must stay outside approved rows')

    other = next(row for row in accepted if row['partition'] == 'test_hard'
                 and row['annotation']['primary_intent'] == 'other')
    clarify = next(row for row in accepted if row['partition'] == 'test_hard'
                   and row['annotation']['policy_action'] == 'CLARIFY')
    escalation_case = next(case for row, case in paired if row['record_id'] == escalation['record_id'])
    checks = verify_policy_paths(escalation, escalation_case['workflow_event'], other, clarify)

    bad_right = copy.deepcopy(right)
    bad_right[0]['input_hash'] = 'deliberately-stale'
    try:
        merge(rows, left, bad_right, **VOTERS)
    except ValueError as error:
        require('input or policy changed' in str(error), f'Unexpected rejection: {error}')
    else:
        raise RuntimeError('Stale annotation fingerprint was accepted')
    train_row = next(row for row in rows if row['partition'] == 'train_gold')
    corrupted = {**other, 'grouping': {**other['grouping'], 'family_id': train_row['grouping']['family_id']}}
    conflict = leakage_audit([train_row, corrupted])
    require(any(finding['type'] == 'family_id' for finding in conflict), 'Cross-fold family leak was missed')
    checks.update(stale_annotation_rejected=True, cross_fold_family_leak_detected=True)

    # The production evaluator requires the merge status. Keep those records temporary.
    with TemporaryDirectory(prefix='care-roleplay-') as scratch:
        baseline, routed, validation = run_baseline(Path(scratch), rows, accepted)

    walkthrough = []
    for (row, case), a, b in zip(paired, left, right):
        ident = row['record_id']
        prediction = routed.get(ident)
        walkthrough.append({
            'record_id': ident, 'input_hash': hash_inputs(row['inputs']),
            'partition': row['partition'], 'inputs': row['inputs'],
            'scripted_vote_a': a['annotation']['primary_intent'],
            'scripted_vote_b_initial': b['annotation']['primary_intent'],
            'reference_intent': case['intent'], 'reference_action': case['action'],
            'needs_clarification': a['annotation']['needs_clarification'],
            'secondary_intents': case.get('secondary', []), 'evidence': a['annotation']['evidence'],
            'rationale': case.get('rationale'), 'simulated_adjudication': resolved.get(ident),
            'baseline_prediction': prediction.get('prediction') if prediction else None,
            'baseline_action': prediction.get('action') if prediction else None,
        })
    report = {
        'scope': 'synthetic_roleplay_only', 'run_id': run_id, 'software_acceptance': 'PASS',
        'policy_version': 'care-prep-v1', 'fixture_sha256': hashlib.sha256(FIXTURES.read_bytes()).hexdigest(),
        'actual_human_gold_added': 0, 'actual_clinical_signoffs_added': 0, 'external_api_calls': 0,
        'clinical_roleplay': {
            'reviewed_workflow_event_case': escalation['record_id'],
            'expected_action': 'ESCALATE', 'risk_review_status': 'not_assessed',
            'disposition': escalation['provenance']['adjudication_reason'],
            'roleplay_scope': '模拟复核独立接管信号、升级优先级及待复核队列',
        },
        'scripted_annotation_merge': {'first_pass': first_stats, 'after_adjudication': second_stats},
        'data_validation': validation, 'software_acceptance_checks': checks,
        'synthetic_baseline': baseline, 'case_walkthrough': walkthrough,
    }
    report_path = REPORTS / run_id / 'summary.json'
    write_json(report_path, report)
    print(f'PASS: {len(rows)} roleplay cases; report: {report_path}')


if __name__ == '__main__':
    main()
