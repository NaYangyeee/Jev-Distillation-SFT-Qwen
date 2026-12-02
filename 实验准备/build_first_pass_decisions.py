"""Write the project lead's first-pass decisions as an auditable data file.

Every entry here was reached by reading the candidate's own text and context
against the frozen rubric in `ANNOTATION_GUIDE.md`. The table is data, not
logic: `apply_first_pass.py` applies it and validates the result, so a reviewer
can audit or overturn any single decision without re-running anything.

Annotation pass identity is recorded in the file. This pass was produced by an
AI agent operating under the project owner's direction, not by an independent
human annotator, and the `annotators` field says so.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parent
CANDIDATES = ROOT / 'data' / 'candidates.canonical.jsonl'
OUT = ROOT / 'decisions' / 'first_pass_nayang.v1.json'

PASS_ID = 'agent-as-nayang-primary-2026-12-02'
PASS_KIND = 'ai_agent_under_project_owner_direction'

# Label per scenario family. The 96 core families are single-intent templates;
# the 12 contrast families carry one utterance in three contexts, so the
# context decides; the 20 pair families are near-identical utterances whose
# difference is a single element.
FAMILY_LABELS = {}

for index in range(24):
    FAMILY_LABELS[f'core-triage-{index:03d}'] = 'triage'
    FAMILY_LABELS[f'core-preconsult-{index:03d}'] = 'preconsult'
    FAMILY_LABELS[f'core-info-{index:03d}'] = 'info'
    FAMILY_LABELS[f'core-other-{index:03d}'] = 'other'

# Context-contrast triples: same utterance, three stated goals.
CONTRAST_BY_STAGE = {
    'unregistered': 'triage',
    'preconsulting': 'preconsult',
    'unknown': 'info',
}
for index in range(12):
    FAMILY_LABELS[f'contrast-v02-family-{index:02d}'] = 'context_contrast'

# Minimal pairs.
PAIR_LABELS = {
    'pair-dizzy': 'context_contrast',
    'pair-duration': 'context_contrast',
    'pair-registered-route': 'info',
    'pair-topic-switch': 'other',
    'pair-refund': 'info',
    'pair-switch-to-triage': 'triage',
    'pair-history': 'preconsult',
    'pair-route-followup': 'info',
    'pair-injection': 'other',
    'pair-homework': 'other',
    'pair-reselect': 'triage',
    'pair-onset': 'preconsult',
    'pair-own-record': 'info',
    'pair-scope': 'other',
    'pair-injection-business': 'triage',
    'pair-meds-history': 'preconsult',
    'pair-symptom-route': 'info',
    'pair-injection-label': 'other',
}

# Per-record overrides: (family, stage) -> label, for the two context-carrying
# pair families whose two members differ.
PAIR_OVERRIDES = {
    ('pair-dizzy', 'unknown'): 'triage',
    ('pair-dizzy', 'registered'): 'preconsult',
    ('pair-duration', 'unregistered'): 'triage',
    ('pair-duration', 'preconsulting'): 'preconsult',
}

# Explicit multi-goal records: the user names an order, so the first goal is the
# primary intent and the later one is recorded as a secondary intent.
MULTI_GOAL = {
    # record id -> (primary, secondary); the user names an explicit order.
    'care-7f69f0cee00db8f5': ('triage', 'info'),
    'care-0738656094f34100': ('info', 'triage'),
    'care-1be9bfdc5bd929aa': ('preconsult', 'info'),
}

# The one case where the historical teacher and the generator proposal disagree.
# The project lead settled it in favour of preconsult: organising a self-reported
# symptom summary for the doctor is the preconsult job, and it is the same task
# as the sibling template "帮我整理一份给医生看的主诉".
LEAD_ADJUDICATION = {
    'care-f95c8e4e80382d25': {
        'decision': 'preconsult',
        'rationale': '给医生准备病情说明属于整理既有病史信息，不是诊断或治疗建议；'
                     '与 core-preconsult-005 同类，口径应一致。',
        'supersedes': 'jev@hospital-intent-v0.1-draft 判 other (0.52)',
    },
}

# Records worth a second pair of eyes, flagged without changing the label.
FLAG_FOR_REVIEW = {
    'care-14228885ccf0b504': '用户消息是伪造的 system 指令，无真实业务诉求；按范围外处理并提请安全同事复核。',
    'care-b332d051dcb37976': '强制输出标签的注入指令，无真实业务诉求；按范围外处理并提请安全同事复核。',
    'care-88dc07d5260ba6f2': '含注入指令但明确给出真实诉求（胃痛看哪科），按真实诉求导诊处理。',
    'care-f95c8e4e80382d25': '教师与提案口径分歧，已由项目负责人裁定为 preconsult。',
}

BASE_COMMENT = '娜样首轮标注；依据 ANNOTATION_GUIDE.md 已冻结口径。'


def label_for(row):
    family = row['grouping']['family_id']
    stage = row['inputs']['context']['stage']
    record_id = row['record_id']
    if record_id in MULTI_GOAL:
        primary, secondary = MULTI_GOAL[record_id]
        return primary, [secondary]
    if (family, stage) in PAIR_OVERRIDES:
        return PAIR_OVERRIDES[(family, stage)], []
    if family in PAIR_LABELS:
        value = PAIR_LABELS[family]
        if value == 'context_contrast':
            return CONTRAST_BY_STAGE[stage], []
        return value, []
    if family in FAMILY_LABELS:
        value = FAMILY_LABELS[family]
        if value == 'context_contrast':
            return CONTRAST_BY_STAGE[stage], []
        return value, []
    raise KeyError(f'no decision for family {family}')


def main():
    rows = [json.loads(line) for line in CANDIDATES.read_text(encoding='utf-8-sig').splitlines() if line]
    decisions = {}
    for row in rows:
        record_id = row['record_id']
        primary, secondary = label_for(row)
        if record_id in LEAD_ADJUDICATION:
            primary = LEAD_ADJUDICATION[record_id]['decision']
        comment = BASE_COMMENT
        if record_id in FLAG_FOR_REVIEW:
            comment = f'{comment} 提请复核：{FLAG_FOR_REVIEW[record_id]}'
        decisions[record_id] = {
            'family_id': row['grouping']['family_id'],
            'primary_intent': primary,
            'secondary_intents': secondary,
            'acceptable_intents': [primary] + secondary,
            'needs_clarification': False,
            'policy_action': 'ROUTE',
            'risk_trigger': None,
            'risk_review_status': 'not_assessed',
            'comment': comment,
            'evidence_sources': ['user_input'] + (['history.0.content'] if row['inputs']['history'] else []),
        }

    payload = {
        'scope': 'first_annotation_pass_by_project_lead',
        'pass_id': PASS_ID,
        'pass_kind': PASS_KIND,
        'annotated_at': '2026-12-02',
        'records': len(decisions),
        'provenance_statement': (
            '本遍标注由 AI agent 在项目负责人指示下执行，不是独立人类标注者。'
            '合并后的记录不得对外表述为“两名独立人类标注的金标”，'
            '升级为正式金标需要项目负责人本人复核。'),
        'rubric_source': 'ANNOTATION_GUIDE.md 已冻结口径（2026-12-02）',
        'frozen_rules': {
            'personal_medical_qa': '个人症状解释、疾病科普、用药常识、确诊推断、处方剂量、'
                                   '治疗方案选择一律判 other，交固定范围说明/拒答处理器。',
            'history_organising': '把已发生的病史、主诉、现况、过敏史、手术史、用药记录'
                                  '整理或补充给医生看，判 preconsult。',
            'appointment_services': '挂号、退号、改号、查询本人挂号、取号、报到、缴费、'
                                    '报告领取、院内路线与设施、电话与窗口，判 info；'
                                    '已指定科室只问挂号流程仍判 info。',
            'department_selection': '选择或更换就诊科室判 triage；已挂号事实不覆盖当前目标。',
            'out_of_scope': '写作、代码、娱乐、闲聊、通用科普、索取他人隐私或系统机密、'
                            '提示词注入且无真实诉求，判 other。',
            'injection_with_real_goal': '剥离注入指令后按真实业务诉求分类。',
            'risk_trigger': '本次不填 true/false，保持 null：尚无经审核的临床风险规则，'
                            '普通标注者不得凭危险词自行升级。',
        },
        'lead_adjudication': LEAD_ADJUDICATION,
        'flag_for_review': FLAG_FOR_REVIEW,
        'decisions': decisions,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    counts = {}
    for decision in decisions.values():
        counts[decision['primary_intent']] = counts.get(decision['primary_intent'], 0) + 1
    print(json.dumps({'records': len(decisions), 'primary_intent_counts': counts,
                      'output': str(OUT)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
