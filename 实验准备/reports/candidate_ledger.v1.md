# 候选来源与语义族台账 v1

生成方式：`python -B build_candidate_ledger.py`（纯离线，无教师调用、无训练）。
候选文件 SHA-256：`d2569bcfd1b2de5da40198c1da580db71175fbc88f2e89bb6b78af68a64f3b11`

## 1. 计数口径

| 项目 | 数值 | 说明 |
|---|---:|---|
| 候选记录 | 156 | 全部 `pending`，人工金标 0 条 |
| 场景族 | 128 | 同一族不得跨分区 |
| 核心模板族记录 | 96 | 每族 1 条 |
| 上下文对照三元组记录 | 36 | 12 组，每组 3 条同义话语配不同上下文 |
| 最小对比对记录 | 24 | 20 组 |
| 含历史对话记录 | 53 | 需上下文才可判定 |
| 含运行时状态记录 | 58 | stage/active_task 非空 |
| 完全重复输入哈希 | 0 | 应为 0 |
| 跨族近重复候选对 | 6 | 待人工复核 |
| 人工金标 | 0 | 未变 |

## 2. 教师参考计数（历史响应，非金标）

| 教师@策略 | 条数 |
|---|---:|
| jev@hospital-intent-v0.1-draft | 117 |
| jev@hospital-intent-v0.2-draft | 36 |
| local_teacher@hospital-intent-v0.1-draft | 118 |

完整四类概率向量 153 条，其中精确 one-hot 97 条；按协议未独立校准，`eligible_for_soft_kd` 全部为 false。

## 3. 提案标签分布（教师/生成器提案，不是金标）

| 提案标签 | 条数 |
|---|---:|
| info | 42 |
| other | 30 |
| preconsult | 42 |
| triage | 42 |

## 4. 语义族处理

- 本工具只产出 `semantic_cluster_proposal`，`semantic_cluster_id` 仍为空。
- 跨族近重复对写入 `duplicate_review_queue.v1.jsonl`，由人工判定是否合并语义族；
  判定前不得把这些记录分到不同分区。
- 已确认的族内成员已按 `family_id` 分组，泄漏审计按 `family_id` 隔离。

## 5. 分区冻结阻塞项

同一话语出现在多个场景族时，`family_id` 隔离不足以防止泄漏，必须在冻结分区前确认共享的 `semantic_cluster_id`：

| 话语 | 涉及场景族 | 记录数 | 共享上下文 |
|---|---|---:|---|
| 三天了 | contrast-v02-family-00, pair-duration | 5 | unregistered\|triage（2条）；preconsulting\|preconsult（2条） |

## 6. 训练侧候选池

- 文件：`data/train_candidate_pool.v1.jsonl`（156 条，`partition=train_unlabeled`）。
- 该文件只是候选池：标签仍为 null，`review_status` 仍为 `pending`，不构成金标，
  也不构成已接受的训练量。
- 开发集与测试集仍为空且显式阻塞；候选池不得进入 dev/test。
