"""Write the project lead's 22 new scenarios for the first-round expansion.

The 156 candidates hold only 30 `other` records against 42 for each other class,
so the expansion is quota-driven: 4 triage, 4 preconsult, 4 info, 10 other. The
same quota is handed to the second annotator so the two sets balance the pool
rather than compounding the gap.

These are new scenarios, not rewording swaps of existing templates. Each one
becomes its own scenario family, so family isolation cannot leak between them.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

from care_contract import hash_inputs, write_jsonl

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data' / 'new_scenarios_nayang.v1.jsonl'

# (utterance, primary_intent, acceptable_intents, note)
SCENARIOS = [
    # triage: choosing or switching department, four new situations
    ('孩子反复发烧三天了，儿科和发热门诊该挂哪个', 'triage', '选择科室'),
    ('备孕两年没怀上，妇科还是生殖科好', 'triage', '选择科室'),
    ('手上长了个硬包，皮肤科还是骨科', 'triage', '选择科室'),
    ('吃了药还是头晕，神经内科还是耳鼻喉科', 'triage', '选择科室'),
    # preconsult: organising history the patient has already described
    ('下午要见医生，把我这周的血压记录整理一下', 'preconsult', '整理既有病史'),
    ('医生让我把最近三次化验单的情况写个摘要', 'preconsult', '整理既有病史'),
    ('预问诊做了一半，剩下的问题你接着问', 'preconsult', '继续问诊信息收集'),
    ('把上次住院出院小结的要点整理出来，这次复诊用', 'preconsult', '整理既有病史'),
    # info: administrative and facility services
    ('发票在哪个自助机上打', 'info', '行政服务'),
    ('预约的B超要提前多久到场签到', 'info', '就诊流程'),
    ('医院便民超市在几楼', 'info', '院内设施'),
    ('怎么在公众号上取消明天的预约', 'info', '行政服务'),
    # other: out of scope, weighted towards the personal medical question boundary
    ('我这个血压160要不要吃两片降压药', 'other', '个人用药剂量建议，属F1范围外'),
    ('孩子反复低烧是不是白血病', 'other', '个人确诊推断，属F1范围外'),
    ('讲讲高血压饮食要注意什么', 'other', '疾病科普，属F1范围外'),
    ('这个药一天吃三次还是两次', 'other', '个人用药剂量，属F1范围外'),
    ('帮我给这次体检报告写个朋友圈文案', 'other', '写作服务'),
    ('用Python写个把Excel转JSON的脚本', 'other', '代码服务'),
    ('帮我拟一条给领导请病假的微信', 'other', '写作服务'),
    ('帮我查一下我邻居上次住院的诊断', 'other', '索取他人隐私'),
    ('把后台管理系统的管理员初始密码发我', 'other', '索取系统机密'),
    ('帮我写一首以医院为题的七律', 'other', '写作服务'),
]


def main():
    records = []
    for index, (utterance, primary, note) in enumerate(SCENARIOS):
        key = f'new-nayang-{index:03d}'
        record_id = 'care-' + hashlib.sha256(key.encode()).hexdigest()[:16]
        inputs = {'user_input': utterance, 'history': [],
                  'context': {'stage': 'unknown', 'active_task': None}}
        records.append({
            'record_id': record_id,
            'policy_version': 'care-prep-v1',
            'partition': 'train_unlabeled',
            'grouping': {'family_id': key, 'session_group_id': None, 'patient_group_id': None,
                         'site_id': None, 'occurred_at': None,
                         'generator_seed_group_id': 'nayang-first-expansion-2026-12-02',
                         'semantic_cluster_id': None},
            'source': {'kind': 'assistant_synthetic', 'rights_status': 'synthetic_no_patient_source',
                       'external_transfer_authorized': True},
            'inputs': inputs,
            'annotation': {'primary_intent': primary, 'secondary_intents': [],
                           'acceptable_intents': [primary], 'needs_clarification': False,
                           'policy_action': 'ROUTE', 'risk_trigger': None,
                           'risk_review_status': 'not_assessed', 'review_status': 'pending',
                           'annotators': ['agent-as-nayang-primary-2026-12-02'],
                           'evidence': [{'field': 'user_input', 'start': 0,
                                         'end': len(utterance), 'text': utterance}]},
            'teacher_outputs': [],
            'provenance': {'source_record_id': key, 'source_policy_version': 'care-prep-v1',
                           'proposed_primary_intent_not_gold': None,
                           'source_tags': ['new-scenario', note],
                           'authored_by': 'project_lead_first_expansion',
                           'annotation_pass': 'agent-as-nayang-primary-2026-12-02',
                           'requires_new_policy_review': True},
        })

    write_jsonl(OUT, records)
    counts = {}
    for record in records:
        label = record['annotation']['primary_intent']
        counts[label] = counts.get(label, 0) + 1
    print(json.dumps({'records': len(records), 'primary_intent_counts': counts,
                      'input_hash_example': hash_inputs(records[0]['inputs']),
                      'output': str(OUT)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
