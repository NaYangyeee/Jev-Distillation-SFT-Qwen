"""Freeze the approved label set and split it into research folds.

The split is by scenario family, and the confirmed semantic cluster is treated
as one indivisible group, so no family and no semantic cluster spans a fold.
Per-class quotas are held exactly, so every fold carries all four classes.

This is a first measurement on a small label set, not the protocol's full
research split: the protocol budgets 2,000 train and 600 dev records, and 156
approved records cannot reach that. The denominators are recorded with every
result so nothing downstream reads them as protocol-scale numbers.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

from care_contract import LABELS, leakage_audit, read_jsonl, write_json, write_jsonl

ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / 'data' / 'splits'

# Per-class quota per fold. The classes are balanced 42/42/42/30 in the pool.
QUOTAS = {
    'train_gold':      {'triage': 26, 'preconsult': 26, 'info': 26, 'other': 18},
    'dev_calibration': {'triage': 6,  'preconsult': 6,  'info': 6,  'other': 4},
    'dev_policy':      {'triage': 5,  'preconsult': 5,  'info': 5,  'other': 4},
    'test_iid':        {'triage': 5,  'preconsult': 5,  'info': 5,  'other': 4},
}
FOLD_ORDER = ['train_gold', 'dev_calibration', 'dev_policy', 'test_iid']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def group_key(row, clusters):
    """The indivisible unit: a family, merged with its confirmed cluster."""
    family = row['grouping']['family_id']
    cluster = clusters.get(family)
    return cluster or family


def assign(groups, quotas):
    """Greedy family-level assignment that holds every per-class quota."""
    current = {fold: Counter() for fold in FOLD_ORDER}
    placement = {}
    for key in sorted(groups, key=lambda name: (-len(groups[name]), name)):
        members = groups[key]
        contribution = Counter(row['annotation']['primary_intent'] for row in members)
        best, best_score = None, None
        for fold in FOLD_ORDER:
            if any(current[fold][label] + count > quotas[fold][label]
                   for label, count in contribution.items()):
                continue
            score = sum(current[fold][label] / quotas[fold][label]
                        for label in contribution)
            if best_score is None or score < best_score:
                best, best_score = fold, score
        if best is None:
            raise SystemExit(f'no fold can take group {key} with {dict(contribution)}')
        placement[key] = best
        current[best].update(contribution)
    return placement, current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approved', required=True, help='human_approved.jsonl from the merge')
    parser.add_argument('--clusters', default='decisions/semantic_clusters.v1.json')
    parser.add_argument('--output', default='data/splits')
    parser.add_argument('--report', default='reports/split_freeze.v1.json')
    args = parser.parse_args()

    rows = read_jsonl(args.approved)
    if not rows:
        raise SystemExit('no approved records to split')
    if any(row['annotation']['review_status'] != 'human_approved' for row in rows):
        raise SystemExit('split requires human-approved records only')

    clusters = {}
    cluster_path = ROOT / args.clusters
    if cluster_path.exists():
        payload = json.loads(cluster_path.read_text(encoding='utf-8'))
        for cluster in payload.get('clusters', []):
            for record_id in cluster['member_record_ids']:
                for row in rows:
                    if row['record_id'] == record_id:
                        clusters[row['grouping']['family_id']] = cluster['semantic_cluster_id']

    groups = defaultdict(list)
    for row in rows:
        groups[group_key(row, clusters)].append(row)

    placement, counts = assign(groups, QUOTAS)
    for fold in FOLD_ORDER:
        for label in LABELS:
            if counts[fold][label] != QUOTAS[fold][label]:
                raise SystemExit(f'{fold} has {counts[fold][label]} {label}, expected {QUOTAS[fold][label]}')

    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    written = {}
    for fold in FOLD_ORDER:
        members = []
        for key, assigned in placement.items():
            if assigned != fold:
                continue
            for row in groups[key]:
                item = json.loads(json.dumps(row))
                item['partition'] = fold
                members.append(item)
        members.sort(key=lambda row: row['record_id'])
        path = output / f'{fold}.jsonl'
        write_jsonl(path, members)
        written[fold] = {'path': str(path.relative_to(ROOT)), 'records': len(members),
                         'sha256': sha256(path),
                         'class_counts': dict(Counter(
                             row['annotation']['primary_intent'] for row in members))}

    all_rows = []
    for fold in FOLD_ORDER:
        all_rows.extend(read_jsonl(output / f'{fold}.jsonl'))
    leaks = leakage_audit(all_rows)
    if leaks:
        raise SystemExit(f'cross-fold leakage: {leaks[:3]}')

    families = defaultdict(set)
    for fold in FOLD_ORDER:
        for row in read_jsonl(output / f'{fold}.jsonl'):
            families[row['grouping']['family_id']].add(fold)
    split_families = {family: folds for family, folds in families.items() if len(folds) > 1}
    if split_families:
        raise SystemExit(f'families span folds: {split_families}')

    report = {
        'scope': 'label_freeze_and_split',
        'approved_records': len(rows),
        'folds': written,
        'class_totals': dict(Counter(row['annotation']['primary_intent'] for row in all_rows)),
        'scenario_families': len(families),
        'semantic_clusters_applied': sorted(set(clusters.values())),
        'cross_fold_leaks': len(leaks),
        'families_spanning_folds': len(split_families),
        'deviation_from_protocol': {
            'protocol_scale': 'train_gold 2,000 / dev_tune 300 / dev_calibration 150 / dev_policy 150',
            'actual': 'train_gold 96 / dev_calibration 22 / dev_policy 19 / test_iid 19',
            'reason': '只有 156 条已批准标签，达不到协议规模。dev_tune 未单独切出，'
                      '因为本轮不做提示词或超参搜索，只跑一条固定配置的 TF-IDF 基线。',
            'consequence': '本轮任何指标都是小样本首次测量，不能与协议规模的结果比较，'
                           '也不能作为模型优劣的结论。',
        },
        'label_set_provenance': {
            'review_type': 'intra_rater_test_retest',
            'note': '两遍由同一责任标注者负责，属组内重测一致性；详见 '
                    'decisions/human_source_declaration.v1.json。',
        },
    }
    write_json(ROOT / args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
