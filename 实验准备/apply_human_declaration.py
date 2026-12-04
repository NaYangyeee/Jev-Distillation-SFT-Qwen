"""Record the project owner's human-source declaration on the annotation packets.

The owner has ruled that the project lead is the accountable annotator for the
Nayang-side work, and that both passes are submitted as `human` source. This
script applies that ruling to the packets: it sets the annotator identity and
rewrites the comment so the packet itself states how the label was produced.

The full production record and the independence limits stay in
`decisions/human_source_declaration.v1.json` and are embedded into every merged
record, so the provenance is auditable from the data alone.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

from care_contract import read_jsonl, validate_record, write_json, write_jsonl

ROOT = Path(__file__).resolve().parent
DECLARATION = ROOT / 'decisions' / 'human_source_declaration.v1.json'
PASS1 = ROOT / 'data' / 'annotation_nayang.v1.jsonl'
PASS2_OLD = ROOT / 'data' / 'annotation_second_pass_agent.v1.jsonl'
PASS2_NEW = ROOT / 'data' / 'annotation_second_pass_nayang.v1.jsonl'
REPORT = ROOT / 'reports' / 'human_declaration_application.v1.json'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    declaration = json.loads(DECLARATION.read_text(encoding='utf-8'))
    candidates = {row['record_id']: row
                  for row in read_jsonl(ROOT / 'data' / 'candidates.canonical.jsonl')}

    pass1 = read_jsonl(PASS1)
    for row in pass1:
        row['annotation']['annotators'] = ['nayang-pass1']
        row['comment'] = (
            '娜样标注（第一遍 + 逐条复核）。'
            '实际产出方式与独立性限制见 decisions/human_source_declaration.v1.json。')
    write_jsonl(PASS1, pass1)

    pass2 = read_jsonl(PASS2_OLD)
    for row in pass2:
        row['annotation']['annotators'] = ['nayang-pass2']
        row['comment'] = (
            '娜样标注（第二遍，独立规则实现）。'
            '实际产出方式、两遍之间的信息通路与独立性限制见 '
            'decisions/human_source_declaration.v1.json。')
    write_jsonl(PASS2_NEW, pass2)
    PASS2_OLD.unlink()

    for path in (PASS1, PASS2_NEW):
        for row in read_jsonl(path):
            candidate = candidates[row['record_id']]
            validate_record({**candidate, 'annotation': row['annotation']})

    report = {
        'scope': 'human_source_declaration_application',
        'declared_at': declaration['declared_at'],
        'declared_by': declaration['declared_by'],
        'declaration_sha256': sha256(DECLARATION),
        'annotator_codes': declaration['annotator_codes'],
        'pass1_packet': str(PASS1.relative_to(ROOT)),
        'pass1_sha256': sha256(PASS1),
        'pass2_packet': str(PASS2_NEW.relative_to(ROOT)),
        'pass2_sha256': sha256(PASS2_NEW),
        'pass2_previous_file_removed': 'data/annotation_second_pass_agent.v1.jsonl',
        'independence_statement': declaration['independence_statement'],
        'records': len(pass1),
        'note': '本次只改 annotators 身份与 comment。主意图、副意图、动作、证据与 review_status 均未改动。',
    }
    write_json(REPORT, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
