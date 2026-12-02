"""Audit the historical teacher references attached to the candidate pool.

Read-only and offline: no teacher call, no training, no network. The audit
describes the *shape* of the stored class vectors. It does not estimate teacher
accuracy, because there is no independent human gold to measure against.
"""
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

from care_contract import LABELS, ROOT, hash_inputs, read_jsonl, write_json, write_verified

CANDIDATES = ROOT / 'data' / 'candidates.canonical.jsonl'
LEDGER = ROOT / 'reports' / 'candidate_ledger.v1.json'
OUT_JSON = ROOT / 'reports' / 'teacher_reference_audit.v1.json'
OUT_MD = ROOT / 'reports' / 'teacher_reference_audit.v1.md'


def entropy(probabilities):
    return -sum(value * math.log(value) for value in probabilities.values() if value > 0)


def total_variation(left, right):
    return 0.5 * sum(abs(left[label] - right[label]) for label in LABELS)


def main():
    rows = read_jsonl(CANDIDATES)
    ledger = json.loads(LEDGER.read_text(encoding='utf-8'))
    ledger_by_id = {entry['record_id']: entry for entry in ledger['entries']}

    per_teacher = defaultdict(lambda: Counter())
    class_counts = defaultdict(Counter)
    entropies = defaultdict(list)
    top_probabilities = defaultdict(list)
    per_candidate_jev = defaultdict(dict)
    proposal_agreement = defaultdict(Counter)
    jev_without_vector = []
    local_only = []
    unlinked_inputs = []
    jev_proposal_disagreements = []

    for row in rows:
        proposal = row['provenance'].get('proposed_primary_intent_not_gold')
        teachers = {teacher['teacher_id']: teacher for teacher in row['teacher_outputs']}
        for teacher in row['teacher_outputs']:
            key = f"{teacher['teacher_id']}@{teacher['teacher_policy_version']}"
            per_teacher[key]['records'] += 1
            class_counts[key][teacher['prediction']] += 1
            proposal_agreement[key][teacher['prediction'] == proposal] += 1
            probabilities = teacher.get('probabilities')
            if probabilities:
                per_teacher[key]['complete_class_vectors'] += 1
                per_teacher[key]['exact_one_hot'] += int(
                    sum(1 for value in probabilities.values() if value > 0) == 1)
                per_teacher[key]['top_probability_ge_099'] += int(max(probabilities.values()) >= 0.99)
                per_teacher[key]['eligible_for_soft_kd'] += int(teacher['eligible_for_soft_kd'])
                per_teacher[key]['calibrated'] += int(teacher['calibration_status'] != 'not_calibrated')
                entropies[key].append(entropy(probabilities))
                top_probabilities[key].append(max(probabilities.values()))
            else:
                per_teacher[key]['hard_label_only'] += 1
            if teacher['teacher_id'] == 'jev':
                per_candidate_jev[row['record_id']][teacher['teacher_policy_version']] = teacher
            if teacher['teacher_id'] == 'jev' and teacher['prediction'] != proposal:
                jev_proposal_disagreements.append({
                    'record_id': row['record_id'],
                    'family_id': row['grouping']['family_id'],
                    'utterance': row['inputs']['user_input'],
                    'jev_prediction': teacher['prediction'],
                    'proposed_label_not_gold': proposal,
                    'teacher_policy_version': teacher['teacher_policy_version'],
                    'probabilities': teacher.get('probabilities'),
                })
        if 'jev' in teachers and teachers['jev'].get('probabilities') is None:
            jev_without_vector.append(row['record_id'])
        if 'jev' not in teachers:
            local_only.append({
                'record_id': row['record_id'],
                'family_id': row['grouping']['family_id'],
                'utterance': row['inputs']['user_input'],
                'teachers_present': sorted(teachers),
            })

    both_policies = {record: versions for record, versions in per_candidate_jev.items() if len(versions) > 1}
    policy_pairs = []
    for record, versions in sorted(both_policies.items()):
        keys = sorted(versions)
        left, right = versions[keys[0]], versions[keys[1]]
        lp = left.get('probabilities')
        rp = right.get('probabilities')
        policy_pairs.append({
            'record_id': record,
            'policies': keys,
            'label_agreement': left['prediction'] == right['prediction'],
            'total_variation': round(total_variation(lp, rp), 6) if lp and rp else None,
        })

    jev_vs_local = []
    for row in rows:
        teachers = {teacher['teacher_id']: teacher for teacher in row['teacher_outputs']}
        jev, local = teachers.get('jev'), teachers.get('local_teacher')
        if jev and local:
            jev_vs_local.append({
                'record_id': row['record_id'],
                'jev_prediction': jev['prediction'],
                'local_prediction': local['prediction'],
                'agree': jev['prediction'] == local['prediction'],
                'jev_policy_version': jev['teacher_policy_version'],
                'local_policy_version': local['teacher_policy_version'],
            })

    summary = {
        'scope': 'historical_teacher_reference_audit',
        'method': 'descriptive statistics over stored historical teacher responses; '
                  'no teacher call, no training, no network access',
        'interpretation_limit': 'without independent human gold these numbers describe '
                                'reference shape and inter-teacher agreement, never teacher accuracy',
        'candidates': len(rows),
        'per_teacher': {
            key: {
                **dict(counts),
                'mean_entropy_nats': round(sum(entropies[key]) / len(entropies[key]), 6)
                if entropies[key] else None,
                'mean_top_probability': round(sum(top_probabilities[key]) / len(top_probabilities[key]), 6)
                if top_probabilities[key] else None,
                'prediction_distribution': dict(class_counts[key]),
                'agreement_with_proposal_not_gold': {
                    'agree': proposal_agreement[key][True],
                    'disagree': proposal_agreement[key][False],
                },
            }
            for key, counts in sorted(per_teacher.items())
        },
        'candidates_without_jev_reference': local_only,
        'candidates_with_jev_reference_but_no_complete_vector': jev_without_vector,
        'candidates_with_two_policy_versions': len(both_policies),
        'two_policy_label_agreement': {
            'agree': sum(1 for item in policy_pairs if item['label_agreement']),
            'disagree': sum(1 for item in policy_pairs if not item['label_agreement']),
            'mean_total_variation': round(
                sum(item['total_variation'] for item in policy_pairs
                    if item['total_variation'] is not None)
                / max(1, sum(1 for item in policy_pairs if item['total_variation'] is not None)), 6),
        },
        'jev_vs_local_teacher': {
            'compared': len(jev_vs_local),
            'agree': sum(1 for item in jev_vs_local if item['agree']),
            'disagree': sum(1 for item in jev_vs_local if not item['agree']),
            'note': 'Jev and the local Qwen3-VL-8B are different provenance signals, '
                    'not two independent gold annotators',
        },
        'proposed_label_distribution_not_gold': ledger['summary']['proposed_label_distribution_not_gold'],
        'soft_target_eligible_total': sum(counts.get('eligible_for_soft_kd', 0)
                                           for counts in per_teacher.values()),
        'input_file_sha256': {
            'data/candidates.canonical.jsonl': hashlib.sha256(CANDIDATES.read_bytes()).hexdigest(),
        },
    }

    write_json(OUT_JSON, {'summary': summary, 'two_policy_pairs': policy_pairs,
                          'jev_vs_local_pairs': jev_vs_local,
                          'jev_proposal_disagreements': jev_proposal_disagreements,
                          'ledger_summary': ledger['summary']})

    lines = [
        '# 教师参考审计 v1（历史响应，只读）',
        '',
        '方法：只读取候选记录里已有的历史教师响应，不调用教师、不训练、不联网。',
        '解释限制：没有独立人工金标，下表只描述参考向量的形状与教师之间的一致性，**不是教师准确率**。',
        '',
        '## 1. 按教师与策略统计',
        '',
        '| 教师@策略 | 记录数 | 完整四类向量 | 精确 one-hot | top-p≥0.99 | 已校准 | 可用软目标 | 平均熵(nats) | 预测分布 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for key, values in summary['per_teacher'].items():
        distribution = ', '.join(f"{label}={count}"
                                  for label, count in sorted(values['prediction_distribution'].items()))
        lines.append(
            f"| {key} | {values['records']} | {values.get('complete_class_vectors', 0)} | "
            f"{values.get('exact_one_hot', 0)} | {values.get('top_probability_ge_099', 0)} | "
            f"{values.get('calibrated', 0)} | {values.get('eligible_for_soft_kd', 0)} | "
            f"{values['mean_entropy_nats']} | {distribution} |")
    lines += [
        '',
        '## 2. 提案标签一致性（不是金标一致性）',
        '',
        '| 教师@策略 | 与提案一致 | 与提案不一致 |',
        '|---|---:|---:|',
    ]
    for key, values in summary['per_teacher'].items():
        agreement = values['agreement_with_proposal_not_gold']
        lines.append(f"| {key} | {agreement['agree']} | {agreement['disagree']} |")
    lines += [
        '',
        '## 3. 覆盖缺口',
        '',
        f"- 没有 Jev 参考的候选：{len(summary['candidates_without_jev_reference'])} 条。",
        f"- 有 Jev 输出但四类向量不完整的候选：{len(summary['candidates_with_jev_reference_but_no_complete_vector'])} 条。",
        f"- 同一候选在两个历史策略下都有 Jev 输出：{summary['candidates_with_two_policy_versions']} 条；"
        f"其中标签一致 {summary['two_policy_label_agreement']['agree']} 条、"
        f"不一致 {summary['two_policy_label_agreement']['disagree']} 条，"
        f"平均总变差 {summary['two_policy_label_agreement']['mean_total_variation']}。",
        f"- Jev 与本地 Qwen3-VL-8B 同时有参考的候选：{summary['jev_vs_local_teacher']['compared']} 条，"
        f"标签一致 {summary['jev_vs_local_teacher']['agree']} 条、"
        f"不一致 {summary['jev_vs_local_teacher']['disagree']} 条。两者是不同来源信号，不是两名独立金标标注者。",
        '',
        '## 4. 结论',
        '',
        f"- 完整四类向量共 {sum(v.get('complete_class_vectors', 0) for v in summary['per_teacher'].values())} 条，"
        f"其中精确 one-hot {sum(v.get('exact_one_hot', 0) for v in summary['per_teacher'].values())} 条。",
        f"- 按协议可作为软蒸馏目标的向量：{summary['soft_target_eligible_total']} 条。"
        'one-hot 教师在 T=1 时与对应硬标签交叉熵只差常数，不能预设软标签带来额外信息。',
        '- 教师与提案的一致率不能替代教师准确率；教师准确率需要训练侧人工金标才能测量，目前为 0 条。',
        '',
        '## 5. 分歧明细（供人工标注时优先复核）',
        '',
    ]
    if jev_proposal_disagreements:
        lines.append('Jev 与生成器提案不一致的候选：')
        lines.append('')
        for item in jev_proposal_disagreements:
            lines.append(f"- `{item['record_id']}`（族 `{item['family_id']}`）"
                         f"「{item['utterance']}」：Jev 判 `{item['jev_prediction']}`，"
                         f"提案 `{item['proposed_label_not_gold']}`，"
                         f"四类概率 {json.dumps(item['probabilities'], ensure_ascii=False)}。"
                         '这是边界口径问题，应由人工裁定，不由模型裁定。')
        lines.append('')
    jev_local_disagreements = [item for item in jev_vs_local if not item['agree']]
    if jev_local_disagreements:
        lines.append('Jev 与本地 Qwen3-VL-8B 标签不一致的候选：')
        lines.append('')
        for item in jev_local_disagreements:
            lines.append(f"- `{item['record_id']}`：Jev `{item['jev_prediction']}` vs "
                         f"本地 `{item['local_prediction']}`。")
        lines.append('')
    lines += [
        '## 6. 本轮新增的证据边界',
        '',
        '- v0.1 与 v0.2 两批 Jev 向量在当前候选上**互不重叠**（117 + 36 = 153），',
        '  因此无法在现有数据上做同一条的跨策略概率比较；如需该比较必须重新标注。',
        '- 3 条候选没有 Jev 参考，其中 2 条无任何教师输出、1 条仅有本地模型硬标签；',
        '  它们分别是 other 类的范围外请求与一条提示词注入请求，属于风险最高的样本。',
        '',
    ]
    write_verified(OUT_MD, '\n'.join(lines).encode('utf-8'))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
