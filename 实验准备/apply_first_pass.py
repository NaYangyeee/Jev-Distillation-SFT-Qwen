"""Apply a first-pass decision table to an annotation packet.

The packet is the annotator's file. This script only fills `annotation` and
`comment`; `record_id`, `policy_version`, `inputs` and `input_hash` are never
touched, and a mismatch against the canonical candidates is a hard error rather
than a silent overwrite.

Evidence spans are literal slices of the candidate's own text, so the contract
check in `care_contract` verifies every span independently.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

from care_contract import hash_inputs, read_jsonl, validate_record, write_jsonl

ROOT = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evidence_for(inputs, sources):
    items = []
    for source in sources:
        if source == 'user_input':
            text = inputs['user_input']
        elif source.startswith('history.') and source.endswith('.content'):
            index = int(source.split('.')[1])
            text = inputs['history'][index]['content']
        else:
            raise ValueError(f'unsupported evidence field {source}')
        if not text:
            continue
        items.append({'field': source, 'start': 0, 'end': len(text), 'text': text})
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decisions', default='decisions/first_pass_nayang.v1.json')
    parser.add_argument('--packet', default='data/annotation_nayang.v1.jsonl')
    parser.add_argument('--output', default='data/annotation_nayang.v1.jsonl')
    parser.add_argument('--candidates', default='data/candidates.canonical.jsonl')
    parser.add_argument('--report', default='reports/first_pass_application.v1.json')
    args = parser.parse_args()

    decisions = json.loads((ROOT / args.decisions).read_text(encoding='utf-8'))
    packet_path = ROOT / args.packet
    packet = read_jsonl(packet_path)
    candidates = {row['record_id']: row for row in read_jsonl(ROOT / args.candidates)}

    before_hash = sha256(packet_path)
    filled = []
    for row in packet:
        record_id = row['record_id']
        decision = decisions['decisions'].get(record_id)
        if decision is None:
            raise SystemExit(f'{record_id} has no decision; the packet and the table disagree')
        candidate = candidates[record_id]
        if row['inputs'] != candidate['inputs'] or row['input_hash'] != hash_inputs(candidate['inputs']):
            raise SystemExit(f'{record_id} inputs drifted from the canonical candidates')
        row['annotation'] = {
            'primary_intent': decision['primary_intent'],
            'secondary_intents': decision['secondary_intents'],
            'acceptable_intents': decision['acceptable_intents'],
            'needs_clarification': decision['needs_clarification'],
            'policy_action': decision['policy_action'],
            'risk_trigger': decision['risk_trigger'],
            'risk_review_status': decision['risk_review_status'],
            'review_status': 'pending',
            'annotators': [decisions['pass_id']],
            'evidence': evidence_for(row['inputs'], decision['evidence_sources']),
        }
        row['comment'] = decision['comment']
        filled.append(row)

    for row in filled:
        probe = json.loads(json.dumps(candidates[row['record_id']]))
        probe['annotation'] = row['annotation']
        validate_record(probe)

    output = ROOT / args.output
    write_jsonl(output, filled)

    counts = {}
    for row in filled:
        label = row['annotation']['primary_intent']
        counts[label] = counts.get(label, 0) + 1
    report = {
        'scope': 'first_pass_application',
        'pass_id': decisions['pass_id'],
        'pass_kind': decisions['pass_kind'],
        'provenance_statement': decisions['provenance_statement'],
        'records': len(filled),
        'primary_intent_counts': counts,
        'secondary_intent_records': sum(1 for row in filled if row['annotation']['secondary_intents']),
        'clarify_records': sum(1 for row in filled if row['annotation']['needs_clarification']),
        'escalate_records': sum(1 for row in filled if row['annotation']['policy_action'] == 'ESCALATE'),
        'risk_trigger_true_records': sum(1 for row in filled if row['annotation']['risk_trigger'] is True),
        'packet_sha256_before': before_hash,
        'packet_sha256_after': sha256(output),
        'decision_table_sha256': sha256(ROOT / args.decisions),
        'review_status_left_at': 'pending',
        'note': '合并与仲裁由 merge_annotations.py 记录，标注者不自行改 review_status。',
    }
    (ROOT / args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                                    encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
