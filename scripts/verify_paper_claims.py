"""Check that every number quoted in the paper and progress memo matches the data.

The documents are written by hand, so this script re-derives each quoted figure
from the machine-readable artifacts and fails loudly when a document drifts.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'docs' / 'paper'
LEDGER = ROOT / '实验准备' / 'reports' / 'candidate_ledger.v1.json'
AUDIT = ROOT / '实验准备' / 'reports' / 'teacher_reference_audit.v1.json'
# The tracked snapshot is the reference; the live run directory is gitignored.
ARTIFACTS = PAPER / 'artifacts'
ABLATION = ARTIFACTS / 'context_ablation_20261130T080734965303Z.summary.json'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_scenarios():
    path = ROOT / '实验准备' / 'data' / 'new_scenarios_nayang.v1.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line]
    tally = {}
    for row in rows:
        label = row['annotation']['primary_intent']
        tally[label] = tally.get(label, 0) + 1
    return len(rows), tally


def declaration_sha():
    import hashlib
    path = ROOT / '实验准备' / 'decisions' / 'human_source_declaration.v1.json'
    return hashlib.sha256(path.read_bytes()).hexdigest()


def handover_sha():
    import hashlib
    path = ROOT / '实验准备' / 'handover' / 'annotation_you.v1.jsonl'
    return hashlib.sha256(path.read_bytes()).hexdigest()


def briefing_leaks():
    """True when the handover briefing contains candidate text or answers."""
    briefing = (ROOT / '实验准备' / 'handover' / 'SECOND_ANNOTATOR_BRIEFING_ZH.md')
    if not briefing.exists():
        return True
    text = briefing.read_text(encoding='utf-8')
    rows = [json.loads(line) for line in
            (ROOT / '实验准备' / 'data' / 'candidates.canonical.jsonl')
            .read_text(encoding='utf-8-sig').splitlines() if line]
    for row in rows:
        if len(row['inputs']['user_input']) >= 8 and row['inputs']['user_input'] in text:
            return True
        for turn in row['inputs']['history']:
            if len(turn['content']) >= 10 and turn['content'] in text:
                return True
    return '| 用户说 | 标签 |' in text


def main():
    ledger = load(LEDGER)['summary']
    audit = load(AUDIT)['summary']
    ablation = load(ABLATION)
    paper = (PAPER / 'IEEE_draft_v0.4.md').read_text(encoding='utf-8')
    memo = (PAPER / '进度报告_20261202.md').read_text(encoding='utf-8')
    decisions = load(ROOT / '实验准备' / 'decisions' / 'first_pass_nayang.v1.json')
    clusters = load(ROOT / '实验准备' / 'decisions' / 'semantic_clusters.v1.json')
    first_pass = load(ROOT / '实验准备' / 'reports' / 'first_pass_application.v1.json')
    review = load(ROOT / '实验准备' / 'decisions' / 'review_nayang_v2.v1.json')
    declaration = load(ROOT / '实验准备' / 'decisions' / 'human_source_declaration.v1.json')
    freeze = load(ROOT / '实验准备' / 'reports' / 'split_freeze.v1.json')
    baseline = load(ROOT / 'reports' / 'local_runs' / '20261204-nayang-review'
                    / 'gold_baseline' / 'baseline_summary.json')
    merge_stats = load(ROOT / 'reports' / 'local_runs' / '20261204-nayang-review'
                       / 'merged_test_retest' / 'agreement.json')
    review_application = load(ROOT / '实验准备' / 'reports' / 'review_application.v1.json')
    second_pass = load(ROOT / '实验准备' / 'decisions' / 'second_pass_agent.v1.json')
    views = ablation['views']
    v1 = audit['per_teacher']['jev@hospital-intent-v0.1-draft']
    v2 = audit['per_teacher']['jev@hospital-intent-v0.2-draft']
    local = audit['per_teacher']['local_teacher@hospital-intent-v0.1-draft']

    checks = []

    def check(name, condition):
        checks.append((name, bool(condition)))

    check('candidate count', ledger['candidates'] == 156)
    check('scenario families', ledger['scenario_families'] == 128 and '128 scenario families' in paper)
    kinds = ledger['records_by_family_kind']
    check('core singletons', kinds['core_template_singleton'] == 96 and 'Core template singleton | 96 | 96' in paper)
    check('contrast triples', kinds['context_contrast_triple'] == 36 and 'Context-contrast triple | 12 | 36' in paper)
    check('minimal pairs', kinds['minimal_pair'] == 24 and 'Minimal pair | 20 | 24' in paper)
    check('history and state counts',
          ledger['records_with_history'] == 53 and ledger['records_with_runtime_context'] == 58
          and '53 carry dialogue history and 58' in paper)
    check('near-duplicate pairs', ledger['cross_family_near_duplicate_pairs_above_0.80'] == 6
          and 'proposed 6 cross-family near-duplicate pairs' in paper)
    check('proposal distribution',
          ledger['proposed_label_distribution_not_gold'] == {'triage': 42, 'preconsult': 42, 'info': 42, 'other': 30}
          and '42 records to triage, 42 to preconsult, 42 to info, and 30 to other' in paper)
    check('partition freeze blocker', ledger['cross_family_identical_utterance_groups'] == 1
          and len(ledger['partition_freeze_blockers']) == 1)
    check('semantic cluster assignment recorded',
          ledger['semantic_cluster_id_assigned'] == 5
          and ledger['semantic_clusters'] == ['cluster-duration-3days'])

    check('jev v0.1 shape',
          (v1['records'], v1['complete_class_vectors'], v1['exact_one_hot']) == (117, 117, 68)
          and round(v1['mean_entropy_nats'], 3) == 0.130
          and v1['agreement_with_proposal_not_gold']['agree'] == 116)
    check('jev v0.2 shape',
          (v2['records'], v2['complete_class_vectors'], v2['exact_one_hot']) == (36, 36, 29)
          and round(v2['mean_entropy_nats'], 3) == 0.015
          and v2['agreement_with_proposal_not_gold']['agree'] == 36)
    check('local teacher shape', local['records'] == 118 and local['agreement_with_proposal_not_gold']['agree'] == 116)
    check('no calibrated soft targets',
          audit['soft_target_eligible_total'] == 0
          and all(value.get('calibrated', 0) == 0 for value in audit['per_teacher'].values()))
    check('jev versus local agreement',
          audit['jev_vs_local_teacher']['agree'] == 114 and audit['jev_vs_local_teacher']['compared'] == 117)
    check('candidates without a jev reference', len(audit['candidates_without_jev_reference']) == 3)
    check('policy batches are disjoint', audit['candidates_with_two_policy_versions'] == 0)

    expected = {'utterance_only': ('3/8', '0.367', '2/9', '2/9'),
                'utterance_and_history': ('3/8', '0.367', '4/9', '2/9'),
                'full_context': ('2/8', '0.200', '5/9', '2/9')}
    for name, (intent, macro, action, workflow) in expected.items():
        view = views[name]
        check(f'{name} intent', round(view['raw_classification']['accuracy'] * 8) == int(intent[0]))
        check(f'{name} macro f1', f'{view["raw_classification"]["macro_f1"]:.3f}' == macro)
        check(f'{name} action', round(view['calibrated_routing']['action_accuracy'] * 9) == int(action[0]))
        check(f'{name} workflow', round(view['calibrated_routing']['workflow_activation_accuracy'] * 9) == int(workflow[0]))
        check(f'{name} quoted in paper', f'| {intent} | {macro} | {action} | {workflow} |' in paper)

    check('memo reports zero human gold', '人工金标' in memo and '仍 **0 条**' in memo)

    # annotation protocol and first pass
    counts = decisions['decisions']
    tally = {}
    for decision in counts.values():
        tally[decision['primary_intent']] = tally.get(decision['primary_intent'], 0) + 1
    check('first pass covers 156 records', len(counts) == 156 and first_pass['records'] == 156)
    check('first pass class balance', tally == {'triage': 42, 'preconsult': 42, 'info': 42, 'other': 30})
    check('first pass has no escalate or risk trigger',
          first_pass['escalate_records'] == 0 and first_pass['risk_trigger_true_records'] == 0)
    check('first pass recorded as agent pass',
          decisions['pass_kind'] == 'ai_agent_under_project_owner_direction'
          and 'not an independent human' in decisions['provenance_statement'].lower()
          or '不是独立人类标注者' in decisions['provenance_statement'])
    check('paper states the provenance basis',
          'written declaration that records how each pass was actually produced' in paper
          and 'intra-rater test-retest figure rather than inter-rater agreement' in paper)
    check('paper does not claim two independent annotators',
          'labels approved by two independent human annotators is still zero' in paper)
    check('paper warns that agreement is not reliability',
          'not evidence that the proposal is correct' in paper)
    check('semantic cluster confirmed for five records',
          len(clusters['clusters'][0]['member_record_ids']) == 5
          and ledger['semantic_cluster_id_assigned'] == 5)
    check('frozen rubric present', 'F1' in (ROOT / '实验准备' / 'ANNOTATION_GUIDE.md').read_text(encoding='utf-8'))
    check('second annotator briefing present',
          (ROOT / '实验准备' / 'SECOND_ANNOTATOR_BRIEFING_ZH.md').exists())
    scenario_count, scenario_tally = read_scenarios()
    check('new scenarios balanced 4/4/4/10',
          scenario_count == 22
          and scenario_tally == {'triage': 4, 'preconsult': 4, 'info': 4, 'other': 10})

    # 2026-12-04 review and second pass
    reviews = review['reviews']
    review_tally = {}
    for decision in reviews.values():
        label = decision['reviewed_primary_intent']
        review_tally[label] = review_tally.get(label, 0) + 1
    check('review covers all records', len(reviews) == 156)
    check('review changed no label', len(review['label_changes']) == 0
          and review_application['label_changes_vs_first_pass'] == 0)
    check('review kept the class balance', review_tally == tally)
    check('review left every record pending',
          review_application['review_status_left_at'] == 'pending')
    check('review flagged the boundary records',
          len(review['flagged_for_second_annotator']) == 22
          and review_application['flagged_for_second_annotator'] == 22)
    check('review narrowed the evidence spans',
          review_application['evidence_spans'] == 201
          and review_application['evidence_spans'] < 156 * 2)
    check('review states it is not an independent human judgment',
          '不构成协议要求的第二份独立人类判断' in review['provenance_statement'])
    check('second pass covers all records', second_pass['records'] == 156)
    check('second pass reproduces the reviewed labels',
          all(second_pass['decisions'][record_id]['primary_intent']
              == reviews[record_id]['reviewed_primary_intent'] for record_id in reviews))
    check('second pass is recorded as agent work',
          second_pass['pass_kind'] == 'ai_agent_under_project_owner_direction')
    check('handover packet is the untouched original',
          handover_sha() == '94a91e77fbb2c095df9ffdfe6bce6a820fe3099f9fcc9e639a9fc8f872697823')
    check('handover briefing carries no candidate answers',
          not briefing_leaks())
    check('handover record exists',
          (ROOT / '实验准备' / 'handover' / 'DELIVERY_RECORD.md').exists())

    # owner source declaration, label freeze and first gold baseline
    check('declaration records the actual production path',
          all(key in declaration['actual_production_record']
              for key in ('nayang-pass1', 'nayang-pass2')))
    check('declaration states the independence limit',
          '组内重测' in declaration['independence_statement']
          and '不是标注者间' in declaration['independence_statement'])
    check('merge approved every record as test-retest',
          merge_stats['accepted'] == 156 and merge_stats['unresolved'] == 0
          and merge_stats['review_type'] == 'intra_rater_test_retest')
    check('merge embedded the declaration hash',
          merge_stats['source_declaration_sha256'] == declaration_sha())
    check('merge reported the agreement meaning',
          '组内重测' in merge_stats['agreement_interpretation'])
    check('split has no cross-fold leakage',
          freeze['cross_fold_leaks'] == 0 and freeze['families_spanning_folds'] == 0)
    check('split fold sizes', {fold: values['records'] for fold, values in freeze['folds'].items()}
          == {'train_gold': 96, 'dev_calibration': 22, 'dev_policy': 19, 'test_iid': 19})
    check('split kept every class in every fold',
          all(len(values['class_counts']) == 4 for values in freeze['folds'].values()))
    check('split applied the confirmed semantic cluster',
          freeze['semantic_clusters_applied'] == ['cluster-duration-3days'])
    check('baseline denominators match the split',
          baseline['denominators']['train_gold'] == 96
          and baseline['denominators']['dev_calibration'] == 22
          and baseline['denominators']['dev_policy'] == 19
          and baseline['denominators']['test_iid'] == 19)
    check('baseline accuracy and macro f1',
          round(baseline['held_out_metrics']['accuracy'], 3) == 0.579
          and round(baseline['held_out_metrics']['macro_f1'], 3) == 0.568)
    check('baseline action and workflow accuracy',
          round(baseline['held_out_metrics']['action_accuracy'], 3) == 0.421
          and round(baseline['held_out_metrics']['workflow_activation_accuracy'], 3) == 0.421)
    check('baseline temperature and losses',
          round(baseline['calibration']['temperature'], 3) == 0.250
          and round(baseline['calibration']['nll_before'], 3) == 1.080
          and round(baseline['calibration']['nll_after'], 3) == 0.841
          and round(baseline['held_out_metrics']['probability_metrics']['nll'], 3) == 0.839)
    check('the two NLL figures are not mixed across folds',
          'NLL on the calibration fold, before / after | 1.080 / 0.841 | 22 |' in paper
          and 'NLL on the held-out fold after calibration | 0.839 | 19 |' in paper)
    check('baseline class f1 in task order',
          [round(value, 3) for value in baseline['held_out_metrics']['per_class_f1'].values()]
          == [0.8, 0.571, 0.5, 0.4])
    check('paper quotes the baseline numbers',
          '0.579' in paper and '0.568' in paper and '0.250' in paper
          and '19' in paper)
    check('paper labels the agreement as test-retest',
          'test-retest' in paper and 'not inter-rater' in paper)
    check('paper states the small-sample limit',
          '19 held-out records' in paper and 'cannot rank methods' in paper)
    check('paper keeps the safety columns absent',
          'absent rather than zero' in paper)
    check('baseline safety metrics stay empty',
          baseline['safety_metrics']['safety_sensitivity'] is None
          and baseline['safety_metrics']['clinician_reviewed_risk_positive_n'] == 0)

    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(('PASS' if ok else 'FAIL'), name)
    print()
    print(f'{len(checks) - len(failed)}/{len(checks)} claims match the artifacts')
    if failed:
        raise SystemExit('documented numbers drifted from the data: ' + ', '.join(failed))


if __name__ == '__main__':
    main()
