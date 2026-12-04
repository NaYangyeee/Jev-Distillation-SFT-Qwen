"""Merge annotation packets while preserving reviewer provenance."""
import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from jsonschema import ValidationError

from care_contract import hash_inputs, read_jsonl, validate_record, write_json, write_jsonl


SOURCES = ('unknown', 'human', 'agent', 'mixed')


def index_packet(values, expected_ids, allow_partial):
    indexed = {row['record_id']: row for row in values}
    if len(indexed) != len(values):
        raise ValueError('duplicate annotation packet ids')
    if set(indexed) - expected_ids or (not allow_partial and set(indexed) != expected_ids):
        raise ValueError('annotation packet ids mismatch')
    return indexed


def packet_issue(packet, row, expected_hash, name, declared_source):
    if packet is None:
        return 'missing_packet'
    if (packet.get('policy_version') != row['policy_version'] or packet.get('inputs') != row['inputs']
            or packet.get('input_hash') != expected_hash):
        return 'input_or_policy_changed'
    try:
        annotation = packet['annotation']
        if annotation['review_status'] != 'pending' or not isinstance(packet.get('comment', ''), str):
            return 'invalid_annotation'
        validate_record({**row, 'annotation': annotation})
    except (ValidationError, ValueError, KeyError, IndexError, TypeError):
        return 'invalid_annotation'
    if reviewer_source(name, declared_source, annotation) == 'human' and annotation['annotators']:
        recorded_names = {identity.strip().casefold() for identity in annotation['annotators']}
        if recorded_names != {name.casefold()}:
            return 'reviewer_identity_mismatch'
    return None


def reviewer_source(name, declared, annotation):
    identities = [name, *annotation['annotators']]
    if declared != 'mixed' and any(
        identity.strip().casefold().startswith(('agent-as-', 'scripted_role_')) for identity in identities
    ):
        return 'agent'
    return declared


def decision_key(annotation):
    return (annotation['primary_intent'], tuple(sorted(annotation['secondary_intents'])),
            tuple(sorted(annotation['acceptable_intents'])), annotation['needs_clarification'],
            annotation['policy_action'], annotation['risk_trigger'])


def completed(annotation):
    return annotation['policy_action'] is not None and (
        annotation['primary_intent'] is not None or annotation['needs_clarification'] is True
    )


def agreement(votes):
    if not votes:
        return None, None
    n = len(votes)
    observed = sum(left == right for left, right in votes) / n
    left_counts = Counter(left for left, _ in votes)
    right_counts = Counter(right for _, right in votes)
    expected = sum(count * right_counts[label] for label, count in left_counts.items()) / n**2
    return observed, (observed - expected) / (1 - expected) if expected < 1 else None


def merge(rows, left, right, left_name=None, right_name=None, *,
          left_source='unknown', right_source='unknown', partial_diagnostic=False, synthetic_fixture=False,
          test_retest=False, attestation=None):
    if left_source not in SOURCES or right_source not in SOURCES:
        raise ValueError('unknown reviewer source type')
    if any(source == 'human' and not (name or '').strip() for source, name in
           ((left_source, left_name), (right_source, right_name))):
        raise ValueError('declaring a human reviewer requires that reviewer’s explicit identity')
    if test_retest:
        if (left_source, right_source) != ('human', 'human'):
            raise ValueError('test-retest mode requires both sides to be declared human')
        if attestation is None:
            raise ValueError('test-retest mode requires a written owner declaration')
        attestation_path = Path(attestation)
        if not attestation_path.exists():
            raise ValueError('the owner declaration file does not exist')
        attestation_bytes = attestation_path.read_bytes()
        attestation_record = json.loads(attestation_bytes.decode('utf-8'))
        attestation_sha = hashlib.sha256(attestation_bytes).hexdigest()
    else:
        attestation_record, attestation_sha = None, None
    left_name = left_name.strip() if left_name is not None else 'you'
    right_name = right_name.strip() if right_name is not None else 'nayang'
    if not left_name or not right_name or left_name.casefold() == right_name.casefold():
        raise ValueError('distinct annotator identities required')
    if synthetic_fixture and (partial_diagnostic or any(
        r['source']['kind'] != 'assistant_synthetic' or r['provenance'].get('scope') != 'synthetic_roleplay_only'
        for r in rows
    )):
        raise ValueError('fixture mode requires isolated synthetic roleplay records')
    ids = {r['record_id'] for r in rows}
    if len(ids) != len(rows):
        raise ValueError('duplicate candidate ids')
    if any(row['annotation']['review_status'] != 'pending' for row in rows):
        raise ValueError('merge requires pending candidates, not an already reviewed dataset')
    left_packet = index_packet(left, ids, partial_diagnostic)
    right_packet = index_packet(right, ids, partial_diagnostic)

    accepted, unresolved, human_votes, diagnostic_votes = [], [], [], []
    for row in rows:
        record_id = row['record_id']
        x, y = left_packet.get(record_id), right_packet.get(record_id)
        submissions = ((left_name, left_source, x), (right_name, right_source, y))
        expected_hash = hash_inputs(row['inputs'])
        packet_issues = {
            name: issue for name, declared, packet in submissions
            if (issue := packet_issue(packet, row, expected_hash, name, declared)) is not None
        }
        if packet_issues and not partial_diagnostic:
            if 'input_or_policy_changed' in packet_issues.values():
                raise ValueError(f'{record_id}: input or policy changed; re-label after versioning')
            raise ValueError(f'{record_id}: invalid annotation packet ({packet_issues})')

        item = copy.deepcopy(row)
        provenance = item['provenance']
        if synthetic_fixture:
            provenance['merge_scope'] = 'synthetic_roleplay_only'
        votes = {name: packet['annotation'] for name, _, packet in submissions if name not in packet_issues}
        sources = {name: reviewer_source(name, declared, votes[name])
                   for name, declared, _ in submissions if name in votes}
        provenance['review_source_types'] = sources
        provenance['review_votes'] = votes
        provenance['review_comments'] = [packet.get('comment', '') if name in votes else None
                                         for name, _, packet in submissions]
        if packet_issues:
            provenance['adjudication_reason'] = 'packet_validation_required'
            provenance['packet_issues'] = packet_issues
            unresolved.append(item)
            continue

        aa, bb = votes[left_name], votes[right_name]
        eligible_for_approval = synthetic_fixture or (not partial_diagnostic and set(sources.values()) == {'human'})
        both_completed = completed(aa) and completed(bb)
        if both_completed and aa['primary_intent'] is not None and bb['primary_intent'] is not None:
            vote = (aa['primary_intent'], bb['primary_intent'])
            (human_votes if eligible_for_approval else diagnostic_votes).append(vote)

        reason = None
        if not both_completed or decision_key(aa) != decision_key(bb):
            reason = 'incomplete_or_disagreement'
        elif aa['risk_trigger'] is True or aa['policy_action'] == 'ESCALATE':
            reason = 'independent_clinical_or_escalation_review_required'
        elif not eligible_for_approval:
            reason = 'independent_human_review_required'

        if reason:
            provenance['adjudication_reason'] = reason
            unresolved.append(item)
            continue

        annotation = copy.deepcopy(aa)
        annotation.update(review_status='human_approved', annotators=[left_name, right_name],
                          risk_review_status='ops_screened' if aa['risk_trigger'] is False else 'not_assessed')
        evidence = {tuple(sorted(e.items())): e for e in aa['evidence'] + bb['evidence']}
        annotation['evidence'] = list(evidence.values())
        item['annotation'] = annotation
        if test_retest:
            provenance['review_type'] = 'intra_rater_test_retest'
            provenance['source_declaration_sha256'] = attestation_sha
            provenance['source_declaration'] = attestation_record
            provenance['independence_statement'] = attestation_record['independence_statement']
        validate_record(item)
        accepted.append(item)

    observed, kappa = agreement(human_votes)
    return accepted, unresolved, {
        'records': len(rows), 'accepted': len(accepted), 'unresolved': len(unresolved),
        'jointly_class_labeled': len(human_votes), 'class_agreement': observed, 'class_cohen_kappa': kappa,
        'agreement_is_not_a_medical_safety_validation': True,
        'declared_review_sources': {left_name: left_source, right_name: right_source},
        'partial_diagnostic': partial_diagnostic, 'synthetic_fixture': synthetic_fixture,
        'review_type': 'intra_rater_test_retest' if test_retest else 'two_independent_reviewers',
        'source_declaration_sha256': attestation_sha,
        'agreement_interpretation': (
            '组内重测（test-retest / intra-rater）一致性；同一责任标注者下的两套独立程序，'
            '不是标注者间一致性，也不构成标签正确性的证据。'
            if test_retest else '两份声明为独立人类的判断之间的一致性；仍不构成临床安全验证。'),
        'diagnostic_comparison': {
            'jointly_class_labeled': len(diagnostic_votes),
            'class_matches': sum(left == right for left, right in diagnostic_votes),
        },
        'unresolved_by_reason': dict(Counter(row['provenance']['adjudication_reason'] for row in unresolved)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', default='data/candidates.canonical.jsonl')
    parser.add_argument('--left', required=True)
    parser.add_argument('--right', required=True)
    parser.add_argument('--output', required=True, help='new directory for this merge')
    for side in ('left', 'right'):
        parser.add_argument(f'--{side}-name', help=f'actual reviewer identity for the {side} packet')
        parser.add_argument(f'--{side}-source', choices=SOURCES, default='unknown',
                            help=f'verified reviewer provenance for the {side} packet')
    parser.add_argument('--partial-diagnostic', action='store_true',
                        help='inspect matching records in a partial return and quarantine invalid inputs without approval')
    parser.add_argument('--test-retest', action='store_true',
                        help='one accountable annotator, two independent procedures, approved under a written owner declaration')
    parser.add_argument('--attestation', help='owner declaration file required by --test-retest')
    args = parser.parse_args()
    try:
        accepted, unresolved, stats = merge(
            read_jsonl(args.candidates), read_jsonl(args.left), read_jsonl(args.right),
            left_name=args.left_name, right_name=args.right_name,
            left_source=args.left_source, right_source=args.right_source, partial_diagnostic=args.partial_diagnostic,
            test_retest=args.test_retest, attestation=args.attestation,
        )
        dest = Path(args.output)
        dest.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    write_jsonl(dest / 'unresolved.jsonl', unresolved)
    write_jsonl(dest / 'human_approved.jsonl', accepted)
    write_json(dest / 'agreement.json', stats)
    print(stats)


if __name__ == '__main__':
    main()
