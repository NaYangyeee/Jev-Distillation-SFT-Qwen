# claude-r2 更正包交接说明

日期：2026-12-16 · 分区 `train-v1` · 策略 `jev-mvp-f1f6-v1` · 24 族 / 72 行

## 一、这份包解决什么

`reports/project03_20261216/followup.json` 列出的 24 个隔离族，本轮全部处理。根因是 claude-r1 把 96 行整体重写并统一声明为 MiniMax-M3，其中 **20 行的输入与首批逐字相同**——那些行其实是 MiniMax-M3.1-Flash 写的，r1 的模型声明对它们不成立。

**修法：把这 20 行的输入真正改写。** 输入一变，族内三个变体就都由 MiniMax-M3 写成，一个模型覆盖一族，声明与事实一致。同时修掉筛查记录里的情景漂移、历史答非所问、短答缺上下文、标签元数据、澄清歧义与严重度不一致。

**首批原始数据与 claude-r1 归档都没有被改动。** 逐行血缘在 `reports/project03_20261217/claude_r2_lineage.jsonl`。

## 二、交付位置

| 内容 | 路径 |
| --- | --- |
| 收件箱（`p3_revision` 五文件契约） | `distillation_mvp/runs/project-03/inbox/claude/claude-r2/` |
| 记录副本（9 文件，可直接提升为归档） | `distillation_mvp/tasks/generation-v1/revisions/claude-v3/` |
| 逐行血缘 | `distillation_mvp/reports/project03_20261217/claude_r2_lineage.jsonl` |
| 复检结果 | `distillation_mvp/reports/project03_20261217/claude_r2_verification.json` |

收件箱文件：`review_queue.jsonl`（72 行，16 字段，全部 pending）、`train-v1.jsonl`（72 行原始投影）、`changes.jsonl`（72 行逐行记录）、`provenance.json`、`manifest.json`。

记录副本额外含 `diff.md`（逐行前后对照）、`revision_log.jsonl`（逐行台账）、`sha256.json`（指纹清单，含首批原文件指纹供核对）、`handoff_to_codex.md`（本文件）。目录清单与 `p3_revision` 的归档清单一致，可以直接提升为新归档。

## 三、指纹

```
train-v1.jsonl        见 revisions/claude-v3/sha256.json
review_queue.jsonl    见 revisions/claude-v3/sha256.json
changes.jsonl         见 revisions/claude-v3/sha256.json
provenance.json       见 revisions/claude-v3/sha256.json
request_sha256        c4d569a8795c849a9b8f08437e36c5acf8f5c920902dc430a3ff1aeeefc5976e
```

`revisions/claude-v3/sha256.json` 同时记录了 `first_tranche_unchanged`（首批 8 个文件的行数与摘要），可直接核对首批未被改动。

**这个 `request_sha256` 对应的是 r1 验收落地后的筛查状态**（24 族 / 72 行），已写进 `manifest.json`。若筛查状态变化，请重新执行 `python scripts/verify_claude_r2_contract.py` 刷新该值；该脚本会同时用 `p3_revision` 自己的 `receive` 校验整个包。

## 四、复检结果

### 4.1 入口筛查（`distillation_mvp.p3_intake.screen`）

| 运行 | 隔离族 | 历史结构错误 | 近重复命中 | 精确重复 | 准入行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A：语义筛查记录原样 | 32 | 0 | 0 | 0 | 76 |
| B：本地关闭这 24 条记录 | 8 | 0 | 0 | 0 | **84** |

B 轮剩下的 8 个隔离族是 `mvp-p3claude01-01`、`01-02`、`03-01`、`04-01`、`05-01`、`07-01`、`09-01`、`15-01`——**不在 followup 的 24 族范围内**。Codex 自己的 `joint-r1-20261216` 与 `replay-r1-20261216` 用同一份筛查记录跑出的是 24 族隔离、144 条准入，`acceptance-20261216` 跑出的是 32 族隔离、120 条准入。**同一份记录、两种结果，说明筛查记录的应用状态存在分歧**，请 Codex 明确以哪一轮为准。

**已提交的 `configs/p3_family_screen.json` 一条都没有改动。** B 轮的关闭只在本地副本上做，用于对照。

### 4.2 更正契约（`distillation_mvp.p3_revision.receive`）

用 Codex 自己的修订入口校验本包（`scripts/verify_claude_r2_contract.py`，在本地模拟 r1 验收后的状态）：

| 字段 | 值 |
| --- | --- |
| `version` | `claude-r2` |
| `status` | `awaiting_semantic_review` |
| `review_status` | `pending` |
| 请求覆盖 | 24 族 / 72 行（与本包完全对齐） |
| `admission_changes` / `trainable` / `live_calls` | 0 / 0 / 0 |

**本包已通过 `p3_revision` 的全部契约检查**：清单结构、请求指纹、四件套摘要、来源声明、候选集合与隔离集合一致、原始投影逐行一致、卡片与提案未变、逐族族校验、修订后指纹必须变化、变更证据逐族齐备且字段精确匹配、场景不复用、重复与近重复筛查。

包内两处基线口径说明（这是我在校验中确认的契约细节）：

- `changes.jsonl` 是**逐族**一条（`family_id` / `previous_inputs` / `revised_inputs` / `reason`），24 条。
- `revision_log.jsonl` 是**逐行**一条（12 个字段），72 条。两者都以**首批**为 before 基线；claude-r1 这一步单独记在 `reports/project03_20261217/claude_r2_lineage.jsonl` 的三段血缘里。

## 五、变更统计

| 项 | 数量 |
| --- | ---: |
| 更正族 | 24 |
| 更正行 | 72 |
| 输入相对首批发生变化的行 | **72**（全部） |
| 输入相对首批未变的行 | **0** |
| 改写 user_input | 36 |
| 改写 history | 4 |
| 改写 tags | 2 |
| 改写 context | 0 |
| 生成模型归属 | 全部 MiniMax-M3（一个族一个模型） |

## 六、请 Codex 做的事

1. **另建版本凭证并重跑全量筛查。** 本包是 `claude-r2`，父包是 `claude-r1`，需要新的接收凭证；按运行手册，接收方须另建版本凭证并重跑全量筛查，未决项保持隔离。
2. **决定筛查记录以哪一轮为准**（见第四节），并相应更新 `configs/p3_family_screen.json` 与其摘要钉住值。本包不代为关闭任何一条记录。
3. **补第二复核人证据。** `p3_revision` 要求 `certify --reviews` 提供逐族理由与逐字锚点，审核者不得是作者。本包的 `changes.jsonl` 已经是逐行台账，但第二复核人的记录需要另行出具。
4. **确认这 24 族是否全部解除隔离**，以及剩余 8 族的处置。

## 七、边界

本轮没有修改 `p3_intake.py`、`p3_guard.py`、`p3_blind.py`、`p3_revision.py` 或 `configs/p3_*.json`；没有降低筛查标准；没有调用付费 JEV；没有启动训练；没有读取冻结评测文本；没有伪造人工审核；没有生成 Dev-v2 数据；没有推送远端。
