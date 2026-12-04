"""Apply the project lead's review to the annotation packet.

Only `annotation` and `comment` are written. `record_id`, `policy_version`,
`inputs` and `input_hash` are never touched, and a mismatch against the
canonical candidates is a hard error rather than a silent overwrite.

`review_status` stays `pending`: a review by the same side that produced the
first pass cannot turn a record into an approved gold label. The reviewer's
identity is recorded in `annotators` alongside the first pass so the packet
records what actually happened.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

from care_contract import hash_inputs, read_jsonl, validate_record, write_json, write_jsonl

ROOT = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', default='decisions/review_nayang_v2.v1.json')
    parser.add_argument('--packet', default='data/annotation_nayang.v1.jsonl')
    parser.add_argument('--output', default='data/annotation_nayang.v1.jsonl')
    parser.add_argument('--candidates', default='data/candidates.canonical.jsonl')
    parser.add_argument('--report', default='reports/review_application.v1.json')
    args = parser.parse_args()

    review = json.loads((ROOT / args.review).read_text(encoding='utf-8'))
    packet_path = ROOT / args.packet
    packet = read_jsonl(packet_path)
    candidates = {row['record_id']: row for row in read_jsonl(ROOT / args.candidates)}

    before = sha256(packet_path)
    applied = []
    for row in packet:
        record_id = row['record_id']
        decision = review['reviews'].get(record_id)
        if decision is None:
            raise SystemExit(f'{record_id} has no review decision')
        candidate = candidates[record_id]
        if (row['inputs'] != candidate['inputs']
                or row['input_hash'] != hash_inputs(candidate['inputs'])
                or row['policy_version'] != candidate['policy_version']):
            raise SystemExit(f'{record_id} inputs or policy drifted from the canonical candidates')
        annotation = {
            'primary_intent': decision['reviewed_primary_intent'],
            'secondary_intents': decision['secondary_intents'],
            'acceptable_intents': decision['acceptable_intents'],
            'needs_clarification': decision['needs_clarification'],
            'policy_action': decision['policy_action'],
            'risk_trigger': decision['risk_trigger'],
            'risk_review_status': decision['risk_review_status'],
            'review_status': 'pending',
            'annotators': sorted({review['review_id'],
                                  *row['annotation'].get('annotators', [])}),
            'evidence': decision['evidence'],
        }
        row['annotation'] = annotation
        comment = (f"娜样复核（{review['reviewed_at']}）：{decision['reason']}"
                   f" 复核结论：{decision['disposition']}。")
        if decision['flag_for_second_annotator']:
            comment += ' 本条已标记，第二标注者应独立重点判断。'
        row['comment'] = comment
        applied.append(row)

    for row in applied:
        probe = json.loads(json.dumps(candidates[row['record_id']]))
        probe['annotation'] = row['annotation']
        validate_record(probe)

    output = ROOT / args.output
    write_jsonl(output, applied)

    tally = {}
    for row in applied:
        label = row['annotation']['primary_intent']
        tally[label] = tally.get(label, 0) + 1
    report = {
        'scope': 'review_application',
        'review_id': review['review_id'],
        'review_kind': review['review_kind'],
        'provenance_statement': review['provenance_statement'],
        'records': len(applied),
        'reviewed_label_counts': tally,
        'label_changes_vs_first_pass': len(review['label_changes']),
        'flagged_for_second_annotator': len(review['flagged_for_second_annotator']),
        'escalate_records': sum(1 for row in applied if row['annotation']['policy_action'] == 'ESCALATE'),
        'clarify_records': sum(1 for row in applied if row['annotation']['needs_clarification']),
        'risk_trigger_true_records': sum(1 for row in applied if row['annotation']['risk_trigger'] is True),
        'evidence_spans': sum(len(row['annotation']['evidence']) for row in applied),
        'packet_sha256_before': before,
        'packet_sha256_after': sha256(output),
        'review_table_sha256': sha256(ROOT / args.review),
        'review_status_left_at': 'pending',
        'note': '复核不改变 review_status；同一侧的复核不构成协议要求的第二份独立人类判断。',
    }
    write_json(ROOT / args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
