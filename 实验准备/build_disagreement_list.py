"""Turn a merge output into a reviewable adjudication table.

`merge_annotations.py` keeps every record that could not be approved in
`unresolved.jsonl` with both votes attached. This tool renders those records as
a flat table that a reviewer can work through: what each side said, the
evidence each side cited, why the record is unresolved, and whether the record
is waiting for a second opinion or for a clinical decision.

Nothing here decides anything. It produces the queue; the project lead or the
clinical reviewer signs it.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

from care_contract import read_jsonl, write_json, write_jsonl

REASON_LABELS = {
    'incomplete_or_disagreement': '两侧判断不一致或有一侧未完成',
    'independent_human_review_required': '需要两份独立人类判断',
    'independent_clinical_or_escalation_review_required': '需要独立的临床/升级复核',
    'packet_validation_required': '标注包校验未通过',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unresolved', required=True, help='unresolved.jsonl from a merge output')
    parser.add_argument('--agreement', help='agreement.json from the same merge output')
    parser.add_argument('--candidates', default='data/candidates.canonical.jsonl')
    parser.add_argument('--output', required=True, help='directory for the adjudication table')
    args = parser.parse_args()

    unresolved = read_jsonl(args.unresolved)
    candidates = {row['record_id']: row for row in read_jsonl(args.candidates)}

    table = []
    for row in unresolved:
        provenance = row['provenance']
        votes = provenance.get('review_votes', {})
        comments = provenance.get('review_comments', [])
        reason = provenance.get('adjudication_reason', 'unknown')
        left_name, right_name = list(votes) if len(votes) == 2 else (None, None)
        left = votes.get(left_name, {})
        right = votes.get(right_name, {})
        table.append({
            'record_id': row['record_id'],
            'family_id': row['grouping']['family_id'],
            'utterance': row['inputs']['user_input'],
            'context': row['inputs']['context'],
            'reason': reason,
            'reason_label': REASON_LABELS.get(reason, reason),
            'needs_clinical_decision': reason == 'independent_clinical_or_escalation_review_required',
            'left_reviewer': left_name,
            'left_intent': left.get('primary_intent'),
            'left_action': left.get('policy_action'),
            'left_secondary': left.get('secondary_intents'),
            'left_evidence': left.get('evidence'),
            'right_reviewer': right_name,
            'right_intent': right.get('primary_intent'),
            'right_action': right.get('policy_action'),
            'right_secondary': right.get('secondary_intents'),
            'right_evidence': right.get('evidence'),
            'intent_agreement': (left.get('primary_intent') == right.get('primary_intent')
                                 if left and right else None),
            'comments': comments,
            'adjudication': None,
        })

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / 'adjudication_queue.jsonl', table)
    summary = {
        'scope': 'adjudication_queue',
        'records': len(table),
        'by_reason': dict(Counter(item['reason'] for item in table)),
        'intent_disagreements': sum(1 for item in table if item['intent_agreement'] is False),
        'awaiting_clinical_decision': sum(1 for item in table if item['needs_clinical_decision']),
        'fully_annotated_and_identical': sum(1 for item in table if item['intent_agreement'] is True),
        'note': '本表只排队不裁定。每条记录由项目负责人或临床复核者填写 adjudication 字段。',
    }
    if args.agreement and Path(args.agreement).exists():
        summary['merge_agreement'] = json.loads(Path(args.agreement).read_text(encoding='utf-8'))
    write_json(output / 'adjudication_summary.json', summary)
    print(json.dumps({key: value for key, value in summary.items() if key != 'merge_agreement'},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
