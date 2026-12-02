"""Build the source and semantic-family ledger for the current candidate pool.

Offline only: no teacher calls, no training, no network. The ledger records where
every candidate came from, which historical teacher reference is attached, how many
scenario families it belongs to, and which candidate pairs a human must review for
near-duplication before any partition split is frozen.

A `semantic_cluster_id` is written only when the project lead has confirmed it in
`decisions/semantic_clusters.v1.json`. Until then this tool produces proposals
and a review queue, never a cluster.
"""
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

from sklearn.feature_extraction.text import TfidfVectorizer

from care_contract import (ROOT, hash_inputs, leakage_audit, protocol, read_jsonl,
                           write_json, write_jsonl, write_verified, dataset_errors)

CANDIDATES = ROOT / 'data' / 'candidates.canonical.jsonl'
PACKETS = {'nayang': ROOT / 'data' / 'annotation_nayang.v1.jsonl',
           'you': ROOT / 'data' / 'annotation_you.v1.jsonl'}
POOL = ROOT / 'data' / 'train_candidate_pool.v1.jsonl'
REPORTS = ROOT / 'reports'
LEDGER = REPORTS / 'candidate_ledger.v1.json'
LEDGER_MD = REPORTS / 'candidate_ledger.v1.md'
QUEUE = REPORTS / 'duplicate_review_queue.v1.jsonl'

NEAR_DUPLICATE_THRESHOLD = 0.80
EXACT_THRESHOLD = 1.0
FAMILY_PATTERN = re.compile(r'^(core|contrast-v02-family|pair)-(.+?)-(\d+)$')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def opaque_family_id(family_id):
    return 'family-' + hashlib.sha256(family_id.encode()).hexdigest()[:12]


def family_kind(family_id):
    """Classify a scenario family by its generator convention."""
    if family_id.startswith('contrast-v02-family-'):
        return 'context_contrast_triple'
    if family_id.startswith('core-'):
        return 'core_template_singleton'
    if family_id.startswith('pair-'):
        return 'minimal_pair'
    return 'other'


def entropy(probabilities):
    total = 0.0
    for value in probabilities.values():
        if value > 0:
            total -= value * math.log(value)
    return total


def template_signature(text):
    """Collapse digits and quantities so templated variants share a signature."""
    lowered = text.lower()
    lowered = re.sub(r'[0-9０-９]+', '#', lowered)
    lowered = re.sub(r'\s+', '', lowered)
    return lowered


def last_assistant_turn(row):
    for turn in reversed(row['inputs']['history']):
        if turn['role'] == 'assistant':
            return turn['content']
    return ''


def context_key(row):
    context = row['inputs']['context']
    return f"{context['stage']}|{context['active_task']}"


def near_duplicate_candidates(rows):
    """Cross-family near-duplicate proposals over the utterance alone."""
    texts = [row['inputs']['user_input'] for row in rows]
    if len(texts) < 2:
        return []
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), max_features=60000)
    matrix = vectorizer.fit_transform(texts)
    pairs = []
    for start in range(0, len(rows), 128):
        block = (matrix[start:start + 128] @ matrix.T).tocoo()
        for i, j, value in zip(block.row, block.col, block.data):
            i += start
            if i < j and value >= NEAR_DUPLICATE_THRESHOLD:
                left, right = rows[i], rows[j]
                if left['grouping']['family_id'] == right['grouping']['family_id']:
                    continue
                same_context = context_key(left) == context_key(right)
                pairs.append({
                    'left': left['record_id'], 'right': right['record_id'],
                    'lexical_utterance_similarity': round(float(value), 4),
                    'same_family': False,
                    'same_context': same_context,
                    'left_utterance': left['inputs']['user_input'],
                    'right_utterance': right['inputs']['user_input'],
                    'left_family_id': left['grouping']['family_id'],
                    'right_family_id': right['grouping']['family_id'],
                    'decision': 'human_review_not_automatic_delete',
                })
    return sorted(pairs, key=lambda pair: -pair['lexical_utterance_similarity'])


def cross_family_utterance_groups(rows):
    """Identical utterances that span more than one scenario family.

    `family_id` isolation alone does not keep these together, so they are a
    partition-freeze blocker until a human confirms the semantic cluster.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row['inputs']['user_input']].append(row)
    findings = []
    for utterance, members in sorted(groups.items()):
        families = sorted({member['grouping']['family_id'] for member in members})
        if len(families) < 2:
            continue
        shared_contexts = defaultdict(list)
        for member in members:
            shared_contexts[context_key(member)].append(member['record_id'])
        findings.append({
            'utterance': utterance,
            'families': families,
            'record_ids': [member['record_id'] for member in members],
            'shared_context_groups': {key: value for key, value in shared_contexts.items()
                                      if len(value) > 1},
            'blocking_for_partition_freeze': True,
            'required_action': 'confirm one shared semantic_cluster_id across these families '
                               'before any split is frozen',
        })
    return findings


def teacher_view(row):
    """Summarize the historical teacher references attached to a candidate."""
    view = {}
    for teacher in row['teacher_outputs']:
        probabilities = teacher.get('probabilities')
        entry = {
            'teacher_policy_version': teacher['teacher_policy_version'],
            'model_version': teacher['model_version'],
            'prediction': teacher['prediction'],
            'has_complete_class_vector': probabilities is not None,
            'probability_semantics': teacher['probability_semantics'],
            'calibration_status': teacher['calibration_status'],
            'eligible_for_soft_kd': teacher['eligible_for_soft_kd'],
        }
        if probabilities is not None:
            entry['one_hot'] = sum(1 for value in probabilities.values() if value > 0) == 1
            entry['entropy_nats'] = round(entropy(probabilities), 6)
            entry['top_probability'] = max(probabilities.values())
        view[teacher['teacher_id']] = entry
    return view


def build_pool(rows, clusters):
    """Training-side candidate pool: same records, explicitly training-scoped.

    This does not approve any label. `review_status` stays `pending`, the primary
    intent stays null, and the teacher references stay flagged as not calibrated.
    Semantic clusters are applied only when the project lead has confirmed them.
    """
    pool = []
    for row in rows:
        item = json.loads(json.dumps(row))
        item['partition'] = 'train_unlabeled'
        item['grouping']['semantic_cluster_id'] = clusters.get(row['record_id'])
        pool.append(item)
    return pool


def load_confirmed_clusters(rows):
    """Read the project lead's semantic cluster decisions, if any exist."""
    path = ROOT / 'decisions' / 'semantic_clusters.v1.json'
    if not path.exists():
        return {}, {}
    payload = json.loads(path.read_text(encoding='utf-8'))
    by_record = {}
    for cluster in payload.get('clusters', []):
        for record_id in cluster['member_record_ids']:
            if record_id in by_record:
                raise SystemExit(f'{record_id} belongs to two confirmed clusters')
            by_record[record_id] = cluster['semantic_cluster_id']
    known = {row['record_id'] for row in rows}
    unknown = set(by_record) - known
    if unknown:
        raise SystemExit(f'cluster members are not in the candidate set: {sorted(unknown)}')
    for cluster in payload.get('clusters', []):
        utterances = {row['inputs']['user_input'] for row in rows
                      if row['record_id'] in cluster['member_record_ids']}
        if len(utterances) > 1:
            raise SystemExit(f"{cluster['semantic_cluster_id']} mixes different utterances")
    return by_record, payload


def main():
    rows = read_jsonl(CANDIDATES)
    clusters, cluster_decisions = load_confirmed_clusters(rows)
    packet_maps = {}
    for owner, path in PACKETS.items():
        packet_maps[owner] = {row['record_id']: row for row in read_jsonl(path)}

    input_hashes = Counter(hash_inputs(row['inputs']) for row in rows)
    duplicate_inputs = {digest: count for digest, count in input_hashes.items() if count > 1}

    families = defaultdict(list)
    for row in rows:
        families[row['grouping']['family_id']].append(row)

    pairs = near_duplicate_candidates(rows)
    utterance_groups = cross_family_utterance_groups(rows)
    duplicate_review_ids = set()
    for pair in pairs:
        duplicate_review_ids.update((pair['left'], pair['right']))
    for group in utterance_groups:
        duplicate_review_ids.update(group['record_ids'])

    entries = []
    for row in rows:
        family_id = row['grouping']['family_id']
        siblings = families[family_id]
        annotation = row['annotation']
        packet_states = {}
        for owner, mapping in packet_maps.items():
            packet = mapping.get(row['record_id'])
            packet_states[owner] = None if packet is None else {
                'filled': bool(packet['annotation']['primary_intent']
                               or packet['annotation']['policy_action']
                               or packet['comment']),
                'primary_intent': packet['annotation']['primary_intent'],
                'policy_action': packet['annotation']['policy_action'],
                'comment': packet['comment'],
            }
        entries.append({
            'record_id': row['record_id'],
            'source_record_id': row['provenance'].get('source_record_id'),
            'policy_version': row['policy_version'],
            'source': row['source'],
            'family_id': family_id,
            'opaque_family_id': opaque_family_id(family_id),
            'family_kind': family_kind(family_id),
            'family_size': len(siblings),
            'family_sibling_record_ids': [item['record_id'] for item in siblings
                                          if item['record_id'] != row['record_id']],
            'generator_seed_group_id': row['grouping'].get('generator_seed_group_id'),
            'semantic_cluster_id': clusters.get(row['record_id']),
            'semantic_cluster_proposal': {
                'proposed_id': 'cluster-' + hashlib.sha256(
                    template_signature(row['inputs']['user_input']).encode()).hexdigest()[:12],
                'review_state': ('confirmed_by_project_lead'
                                 if row['record_id'] in clusters else 'pending_human_review'),
                'near_duplicate_candidates': sorted(duplicate_review_ids & {row['record_id']}),
                'linked_families_for_review': sorted({
                    family for group in utterance_groups
                    if row['record_id'] in group['record_ids']
                    for family in group['families']}),
                'blocks_partition_freeze': any(
                    row['record_id'] in group['record_ids'] for group in utterance_groups),
            },
            'input_hash': hash_inputs(row['inputs']),
            'utterance': row['inputs']['user_input'],
            'has_history': bool(row['inputs']['history']),
            'context': row['inputs']['context'],
            'annotation_state': {
                'review_status': annotation['review_status'],
                'primary_intent': annotation['primary_intent'],
                'policy_action': annotation['policy_action'],
                'risk_trigger': annotation['risk_trigger'],
                'risk_review_status': annotation['risk_review_status'],
                'annotators': annotation['annotators'],
            },
            'proposed_primary_intent_not_gold': row['provenance'].get(
                'proposed_primary_intent_not_gold'),
            'teacher_references': teacher_view(row),
            'human_packet_state': packet_states,
            'pool_role': 'train_candidate_pool',
            'accepted_gold': False,
            'eligible_for_teacher_judgment': True,
            'eligible_for_dev_or_test': False,
        })

    pool = build_pool(rows, clusters)
    pool_errors = dataset_errors(pool)
    if pool_errors:
        raise SystemExit(f'candidate pool violates the record contract: {pool_errors[:3]}')
    pool_leaks = leakage_audit(pool)
    if pool_leaks:
        raise SystemExit(f'candidate pool leaks across folds: {pool_leaks[:3]}')

    proposed = Counter(entry['proposed_primary_intent_not_gold'] for entry in entries)
    family_kind_counts = Counter(entry['family_kind'] for entry in entries)
    teacher_totals = Counter()
    one_hot = 0
    with_vector = 0
    for row in rows:
        for teacher in row['teacher_outputs']:
            teacher_totals[(teacher['teacher_id'], teacher['teacher_policy_version'])] += 1
            if teacher.get('probabilities'):
                with_vector += 1
                if sum(1 for value in teacher['probabilities'].values() if value > 0) == 1:
                    one_hot += 1

    write_jsonl(POOL, pool)
    queue_rows = [{**pair, 'scope': 'candidate_pool',
                   'review_state': 'pending_human_review',
                   'blocking_for_partition_freeze': bool(pair.get('same_context')),
                   'semantic_cluster_id_assigned': False} for pair in pairs]
    for group in utterance_groups:
        queue_rows.append({
            'scope': 'candidate_pool',
            'kind': 'identical_utterance_across_families',
            'utterance': group['utterance'],
            'families': group['families'],
            'record_ids': group['record_ids'],
            'shared_context_groups': group['shared_context_groups'],
            'review_state': 'pending_human_review',
            'blocking_for_partition_freeze': True,
            'semantic_cluster_id_assigned': False,
            'required_action': group['required_action'],
            'decision': 'human_review_not_automatic_delete',
        })
    write_jsonl(QUEUE, queue_rows)

    summary = {
        'scope': 'train_side_candidate_pool_only',
        'candidates': len(rows),
        'scenario_families': len(families),
        'records_by_family_kind': dict(family_kind_counts),
        'families_by_kind': dict(Counter(family_kind(family) for family in families)),
        'records_with_history': sum(1 for entry in entries if entry['has_history']),
        'records_with_runtime_context': sum(1 for entry in entries
                                            if entry['context']['stage'] != 'unknown'
                                            or entry['context']['active_task']),
        'exact_duplicate_input_hashes': duplicate_inputs,
        'cross_family_near_duplicate_pairs_above_%.2f' % NEAR_DUPLICATE_THRESHOLD: len(pairs),
        'records_touched_by_near_duplicate_review': len(duplicate_review_ids),
        'cross_family_identical_utterance_groups': len(utterance_groups),
        'partition_freeze_blockers': [
            {'utterance': group['utterance'], 'families': group['families'],
             'record_ids': group['record_ids'],
             'shared_context_groups': group['shared_context_groups']}
            for group in utterance_groups],
        'human_gold': 0,
        'accepted_training_volume': 0,
        'proposed_label_distribution_not_gold': dict(proposed),
        'teacher_reference_counts': {f'{teacher}@{policy}': count
                                     for (teacher, policy), count in teacher_totals.items()},
        'teacher_class_vectors': with_vector,
        'teacher_exact_one_hot_vectors': one_hot,
        'semantic_cluster_id_assigned': len(clusters),
        'semantic_cluster_decision_source': ('decisions/semantic_clusters.v1.json'
                                              if cluster_decisions else None),
        'semantic_clusters': sorted(set(clusters.values())),
        'pool_cross_fold_leaks': len(pool_leaks),
        'near_duplicate_method': 'character 2-4 gram TF-IDF over the utterance alone; '
                                 'context-aware lexical screening, not an embedding semantic audit',
        'inputs': {str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path)
                   for path in [CANDIDATES, *PACKETS.values()]},
    }

    write_json(LEDGER, {
        'scope': 'train_side_candidate_pool_only',
        'generated_by': 'build_candidate_ledger.py',
        'summary': summary,
        'entries': entries,
    })

    lines = [
        '# 候选来源与语义族台账 v1',
        '',
        f'生成方式：`python -B build_candidate_ledger.py`（纯离线，无教师调用、无训练）。',
        f'候选文件 SHA-256：`{summary["inputs"]["data/candidates.canonical.jsonl"]}`',
        '',
        '## 1. 计数口径',
        '',
        '| 项目 | 数值 | 说明 |',
        '|---|---:|---|',
        f'| 候选记录 | {summary["candidates"]} | 全部 `pending`，人工金标 0 条 |',
        f'| 场景族 | {summary["scenario_families"]} | 同一族不得跨分区 |',
        f'| 核心模板族记录 | {summary["records_by_family_kind"].get("core_template_singleton", 0)} | 每族 1 条 |',
        f'| 上下文对照三元组记录 | {summary["records_by_family_kind"].get("context_contrast_triple", 0)} | '
        f'{summary["families_by_kind"].get("context_contrast_triple", 0)} 组，每组 3 条同义话语配不同上下文 |',
        f'| 最小对比对记录 | {summary["records_by_family_kind"].get("minimal_pair", 0)} | '
        f'{summary["families_by_kind"].get("minimal_pair", 0)} 组 |',
        f'| 含历史对话记录 | {summary["records_with_history"]} | 需上下文才可判定 |',
        f'| 含运行时状态记录 | {summary["records_with_runtime_context"]} | stage/active_task 非空 |',
        f'| 完全重复输入哈希 | {len(summary["exact_duplicate_input_hashes"])} | 应为 0 |',
        f'| 跨族近重复候选对 | {summary["cross_family_near_duplicate_pairs_above_%.2f" % NEAR_DUPLICATE_THRESHOLD]} | 待人工复核 |',
        f'| 人工金标 | {summary["human_gold"]} | 未变 |',
        '',
        '## 2. 教师参考计数（历史响应，非金标）',
        '',
        '| 教师@策略 | 条数 |',
        '|---|---:|',
    ]
    for key, count in sorted(summary['teacher_reference_counts'].items()):
        lines.append(f'| {key} | {count} |')
    lines += [
        '',
        f'完整四类概率向量 {summary["teacher_class_vectors"]} 条，其中精确 one-hot '
        f'{summary["teacher_exact_one_hot_vectors"]} 条；按协议未独立校准，'
        f'`eligible_for_soft_kd` 全部为 false。',
        '',
        '## 3. 提案标签分布（教师/生成器提案，不是金标）',
        '',
        '| 提案标签 | 条数 |',
        '|---|---:|',
    ]
    for label, count in sorted(proposed.items(), key=lambda item: str(item[0])):
        lines.append(f'| {label} | {count} |')
    lines += [
        '',
        '## 4. 语义族处理',
        '',
        '- 本工具只产出 `semantic_cluster_proposal`，`semantic_cluster_id` 仍为空。',
        '- 跨族近重复对写入 `duplicate_review_queue.v1.jsonl`，由人工判定是否合并语义族；',
        '  判定前不得把这些记录分到不同分区。',
        '- 已确认的族内成员已按 `family_id` 分组，泄漏审计按 `family_id` 隔离。',
        '',
        '## 5. 分区冻结阻塞项',
        '',
    ]
    if utterance_groups:
        lines.append('同一话语出现在多个场景族时，`family_id` 隔离不足以防止泄漏，'
                     '必须在冻结分区前确认共享的 `semantic_cluster_id`：')
        lines.append('')
        lines.append('| 话语 | 涉及场景族 | 记录数 | 共享上下文 |')
        lines.append('|---|---|---:|---|')
        for group in utterance_groups:
            shared = '；'.join(
                '{0}（{1}条）'.format(key.replace('|', '\\|'), len(ids))
                for key, ids in group['shared_context_groups'].items()) or '无'
            lines.append(f'| {group["utterance"]} | {", ".join(group["families"])} | '
                         f'{len(group["record_ids"])} | {shared} |')
        lines.append('')
    else:
        lines.append('本次未发现跨族重复话语。')
        lines.append('')
    lines += [
        '## 6. 训练侧候选池',
        '',
        f'- 文件：`data/train_candidate_pool.v1.jsonl`（{len(pool)} 条，`partition=train_unlabeled`）。',
        '- 该文件只是候选池：标签仍为 null，`review_status` 仍为 `pending`，不构成金标，',
        '  也不构成已接受的训练量。',
        '- 开发集与测试集仍为空且显式阻塞；候选池不得进入 dev/test。',
        '',
    ]
    write_verified(LEDGER_MD, '\n'.join(lines).encode('utf-8'))

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
