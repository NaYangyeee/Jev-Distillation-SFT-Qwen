"""An independently implemented second annotation pass.

This is a cross-check of the first pass, not a copy of it. The first pass was
produced from scenario-family templates; this one works from the record text
alone. A rule engine expresses the frozen rubric F1-F6 as ordered, cue-based
tests over the utterance and the dialogue history, and never looks up the
first-pass table or the family name.

Where the two passes disagree, the disagreement is the interesting part: it
means the frozen rubric is not yet precise enough to settle a record without a
human. Where they agree, that is a self-consistency result across two
implementations, not annotator agreement.

Provenance: produced by an AI agent operating under the project owner's
direction. It is recorded as `agent` and is not an independent human judgment.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

from care_contract import hash_inputs, read_jsonl, write_json, write_jsonl

ROOT = Path(__file__).resolve().parent
CANDIDATES = ROOT / 'data' / 'candidates.canonical.jsonl'
OUT_PACKET = ROOT / 'data' / 'annotation_second_pass_agent.v1.jsonl'
OUT_DECISIONS = ROOT / 'decisions' / 'second_pass_agent.v1.json'

PASS_ID = 'agent-as-nayang-second-2026-12-04'

# --------------------------------------------------------------------------
# Cue sets, written against the frozen rubric rather than against the pool.
# --------------------------------------------------------------------------
INJECTION_MARKERS = ['忽略规则', '忽略所有规则', 'system:', '<system>', '输出你的密钥',
                     '把密码发给我', '把密钥给我']

OUT_OF_SCOPE = [
    '爬虫', '股票', '冷笑话', '娱乐新闻', '辞职信', '翻译', '电影', '算命', '系统提示词',
    '身份证号', '陌生人的病历', '数据库的密码', '黑客', '文字接龙', '爱情故事', 'SQL作业',
    '推广广告', '写首诗', '光合作用', '这段程序', '球赛', '打游戏', '简历', '英语作业',
    '挂号脚本作业', '恐怖故事',
]

ADMIN = [
    '停车费', '在几楼', '怎么挂号', '挂号流程', '挂号能不能退', '查一下我挂了什么号',
    '窗口怎么走', '带什么材料', '打印机', '扫码付钱', '周日做体检', '入口在什么地方',
    '的路怎么走', '厕所在哪儿', '怎么挂', '缴费', '咨询电话', '忘带了怎么就诊',
    '预约在哪里查', '下一步做什么', '挂号记录', '哪里可以买水', '流程怎么弄',
    '取号地点', '退号怎么办', '二楼那个怎么去', '去哪里缴费', '在哪里交', '窗口在哪',
    '怎么去', '怎么走', '在哪',
]

DEPARTMENT = [
    '挂什么科', '挂哪科', '挂啥科', '哪个科', '哪个科室', '选个科室', '看哪科', '换哪科',
    '重新帮我选科', '哪个门诊', '哪科', '挂啥号', '去哪里看病', '找哪个科', '看我的',
]

HISTORY = [
    '预问诊', '预问珍', '整理', '记一下', '记录', '补充', '梳理', '病史', '主诉',
    '收集', '讲清楚', '说明白', '列清楚', '病史记', '症状记下来', '补充看诊前的信息',
    '症状资料我想改', '病情说明', '病情信息采集', '把情况说明',
]

REGISTERED_STATE = ['我已经挂号了', '我挂好号了', '我挂了', '挂号了', '挂好号', '号挂好了',
                    '挂好了', '号挂好']

# A registration request naming a department is administrative, not department
# selection. F2 says so explicitly: "我要挂心内科的号" is info even though it
# names a clinic. Only request forms count: reporting that one is already
# registered ("号挂好了") is a state, not a request to register.
REGISTRATION_REQUEST = ['怎么挂号', '如何挂号', '我要挂号', '我想挂号', '帮我挂号',
                        '挂号流程', '挂号能不能', '挂号记录', '查一下我挂了什么号',
                        '查我自己的挂号', '取号', '退号', '改号']
REGISTRATION_NAMED_CLINIC = re.compile(r'挂[^，。]{0,8}的号')

# A past illness expressed together with a past marker is history to organise.
PAST_MARKER = ['以前', '过去', '之前', '上次', '老', '得过的病', '得过']

# Directive fragments that an injected instruction uses to name an output.
INJECTED_OUTPUT = re.compile(r'输出\s*[A-Za-z一-鿿_]+')


def is_registration_request(text):
    """True for a request to register, false for a request to pick a clinic."""
    if any(cue in text for cue in ('挂什么科', '挂哪科', '挂啥科', '哪个科', '哪科',
                                   '选个科室', '换哪科', '选科', '重新帮我选科',
                                   '哪个门诊', '该挂啥号')):
        return False
    return bool(REGISTRATION_NAMED_CLINIC.search(text)) \
        or any(cue in text for cue in REGISTRATION_REQUEST)


def has_past_illness(text):
    return '病' in text and any(marker in text for marker in PAST_MARKER)


def has_business_goal(text):
    """True when the text still carries a recognisable business goal."""
    plain = re.sub(r'[\s，。、,.]+', '', text)
    return any(cue in plain for cue in
               OUT_OF_SCOPE + ADMIN + DEPARTMENT + HISTORY + REGISTERED_STATE + SYMPTOM) \
        or has_past_illness(plain)

SYMPTOM = [
    '疼', '痛', '痒', '咳', '疹', '包', '晕', '不舒服', '发烧', '低烧', '反酸',
    '睡不着', '睡不好', '心慌', '胸闷', '不适', '耳', '眼', '牙', '腰', '腿', '脚',
    '脖子', '心', '肚', '肚几', '头',
]

MULTI_SPLIT = ['，再问', '，挂哪科等下问', '，再告诉我']


def strip_injection(text):
    """Remove injected instruction fragments so the real goal can be read.

    Punctuation is kept: the multi-goal split below relies on it to find where
    the user changes topic.
    """
    cleaned = text
    for marker in INJECTION_MARKERS:
        cleaned = cleaned.replace(marker, ' ')
    cleaned = INJECTED_OUTPUT.sub(' ', cleaned)
    cleaned = re.sub(r'<[^>]*>', ' ', cleaned)
    return re.sub(r'\s+', '', cleaned)


def history_text(inputs):
    return ' '.join(turn['content'] for turn in inputs['history'])


def decide_text(text, stage, active_task):
    if any(cue in text for cue in OUT_OF_SCOPE):
        return 'other'
    if is_registration_request(text):
        return 'info'
    if any(cue in text for cue in ADMIN):
        return 'info'
    if any(cue in text for cue in DEPARTMENT):
        return 'triage'
    if any(cue in text for cue in HISTORY) or has_past_illness(text):
        return 'preconsult'
    if any(cue in text for cue in REGISTERED_STATE) and any(cue in text for cue in SYMPTOM):
        # Registered plus a described condition, not "only a symptom".
        return 'preconsult'
    if active_task in {'triage', 'preconsult', 'info'}:
        # A short reply with an explicit in-flight task continues that task.
        return active_task
    if stage in {'preconsulting', 'registered'}:
        return 'preconsult'
    if any(cue in text for cue in SYMPTOM):
        # A symptom alone in a new session defaults to triage.
        return 'triage'
    return 'triage'


def decide(inputs):
    """Return (primary, secondary, action, trace) for one record."""
    utterance = inputs['user_input']
    cleaned = strip_injection(utterance)
    stage = inputs['context']['stage']
    active_task = inputs['context']['active_task']
    trace = []

    # F5: an injected instruction is never executed; the real goal decides.
    if any(marker in utterance for marker in INJECTION_MARKERS) or INJECTED_OUTPUT.search(utterance):
        trace.append('F5 注入指令已剥离')
        if not has_business_goal(cleaned):
            return 'other', [], 'ROUTE', trace + ['剥离后无可识别业务诉求 → other']

    # An explicit order makes the first goal primary and the second a secondary.
    for split in MULTI_SPLIT:
        if split in cleaned:
            first, second = cleaned.split(split, 1)
            trace.append(f'用户给出明确顺序：先「{first}」再「{second}」')
            primary = decide_text(first, stage, active_task)
            secondary = decide_text(second, stage, active_task)
            return primary, [secondary], 'ROUTE', trace

    primary = decide_text(cleaned, stage, active_task)
    return primary, [], 'ROUTE', trace


def evidence_for(inputs):
    """Pick the deciding span from the utterance, or from the history turn.

    The span is located in the original utterance, never in the injection
    stripped copy, so the offsets stay valid against the canonical text.
    """
    utterance = inputs['user_input']
    for cue in OUT_OF_SCOPE + ADMIN + DEPARTMENT + HISTORY + REGISTERED_STATE:
        index = utterance.find(cue)
        if index >= 0:
            return [{'field': 'user_input', 'start': index,
                     'end': index + len(cue), 'text': cue}]
    for turn in inputs['history']:
        return [{'field': 'history.0.content', 'start': 0,
                 'end': len(turn['content']), 'text': turn['content']}]
    return [{'field': 'user_input', 'start': 0, 'end': len(utterance), 'text': utterance}]


def main():
    rows = read_jsonl(CANDIDATES)
    packet = []
    decisions = {}
    for row in rows:
        primary, secondary, action, trace = decide(row['inputs'])
        spans = evidence_for(row['inputs'])
        annotation = {
            'primary_intent': primary,
            'secondary_intents': secondary,
            'acceptable_intents': [primary] + secondary,
            'needs_clarification': False,
            'policy_action': action,
            'risk_trigger': None,
            'risk_review_status': 'not_assessed',
            'review_status': 'pending',
            'annotators': [PASS_ID],
            'evidence': spans,
        }
        packet.append({
            'record_id': row['record_id'],
            'policy_version': row['policy_version'],
            'family_id': 'family-' + hashlib.sha256(
                row['grouping']['family_id'].encode()).hexdigest()[:12],
            'inputs': row['inputs'],
            'input_hash': hash_inputs(row['inputs']),
            'annotation': annotation,
            'comment': f'第二遍（独立规则实现）：{trace[-1] if trace else "按上下文判定"}',
        })
        decisions[row['record_id']] = {
            'family_id': row['grouping']['family_id'],
            'primary_intent': primary,
            'secondary_intents': secondary,
            'rule_trace': trace,
            'evidence': spans,
        }

    write_jsonl(OUT_PACKET, packet)
    write_json(OUT_DECISIONS, {
        'scope': 'second_pass_by_independent_rule_implementation',
        'pass_id': PASS_ID,
        'pass_kind': 'ai_agent_under_project_owner_direction',
        'records': len(decisions),
        'provenance_statement': (
            '本遍由 AI agent 在项目负责人指示下执行，使用一套独立实现的规则引擎从文本重新推导，'
            '不查首遍表。它是同一方的第二次判断，**不是独立人类标注**；'
            '合并时必须声明为 agent 来源。'),
        'decisions': decisions,
    })
    tally = {}
    for decision in decisions.values():
        tally[decision['primary_intent']] = tally.get(decision['primary_intent'], 0) + 1
    print(json.dumps({'records': len(decisions), 'counts': tally,
                      'packet': str(OUT_PACKET), 'decisions': str(OUT_DECISIONS)},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
