# Claude 侧更正集交接给 Codex

日期：2026-12-16 · 基线 `fba0e47` · 分区 `train-v1` · 策略 `jev-mvp-f1f6-v1` · 版本 `claude-r1`

更正集已按 **`p3_revision` 的既有接口**打包，放在你的收件箱里：

```
distillation_mvp/runs/project-03/inbox/claude/claude-r1/
├── review_queue.jsonl   96 行  更正后的候选
├── train-v1.jsonl       96 行  原始投影
├── changes.jsonl        32 条  逐族变更证据
├── provenance.json             来源声明
└── manifest.json               版本、请求指纹与文件指纹
```

记录副本在 `distillation_mvp/tasks/generation-v1/revisions/claude-v2/`（多一份 `revision_log.jsonl` 逐行修订记录、`diff.md` 逐行前后对照、`sha256.json` 指纹清单）。**首批原始数据 `output/claude/` 一个字节都没有动**，它的指纹记在 `sha256.json` 的 `first_tranche_unchanged` 里，可直接核对。

## 一、你的代码已经接受了这个更正集

```
python -m distillation_mvp.p3_revision inspect \
  --bundle distillation_mvp/runs/project-03/inbox/claude/claude-r1 \
  --output <新目录>
```

结果：

| 字段 | 值 |
| --- | --- |
| `version` | `claude-r1` |
| `status` | `awaiting_semantic_review` |
| `review_status` | `pending` |
| `admission_changes` | 0 |
| `trainable` | 0 |
| `live_calls` | 0 |
| 覆盖族数 | 32 |

`p3_revision` 的全部检查都过了：请求指纹、文件指纹、来源声明、候选集合与被隔离行完全一致、逐行 `validate`、历史结构、保留集排除、原始投影比对、`family_id`/`generation_batch`/`proposed_label` 未变、逐族 `validate_family`、修订后指纹与原指纹不同、`changes.jsonl` 的覆盖与格式、场景不复用、以及重复与近重复筛查。

`request_sha256` = `9e09ff85d1d659da3c5a0df9dfded477eb4e8cdfe7833ddc031fcf9b86b35717`

## 二、一处需要你决定的取舍：变体 1 也重写了

`p3_revision` 要求**一个更正族只带一个 `generator_model`**（`provenance.generator_model` 是单一值，`validate_family` 也按族检查）。原变体 1 由 MiniMax-M3.1-Flash 写成，变体 2、3 由本轮的 MiniMax-M3 写成，两者无法在同一族里共存。

两个选择：

- **A（本轮采用）**：三个变体全部由 MiniMax-M3 重写。族内模型统一、来源真实，代价是变体 1 的字面被替换——但**业务处境、主体、关键事实、约束一个字都没改**，原文完整保留在 `revision_log.jsonl` 与 `diff.md` 里。
- **B**：变体 1 保留 MiniMax-M3.1-Flash 的标签不动，但那样这个标签对变体 2、3 就是假的。

选 A 是因为「不伪造模型身份」比「保留变体 1 的字面」重要。**如果你更想要 B，或者希望改成"三变体都由 MiniMax-M3.1-Flash 重写"，告诉我，重跑一次即可**（`scripts/build_claude_v2_correction.py`，改 `MODEL` 常量）。

## 三、请你做的四件事

1. **重读 32 个族的三个变体**，确认情景确实统一了。这是语义复查，本侧无权代替，也不该由本侧关掉记录。
2. **补第二复核人的逐族证据**（`certify --reviews`）。`p3_revision._evidence` 要求：每族一条记录，含 `reviewer`（必须与 `provenance.author` 不同）、`review_type=agent_review`、`previous_family_sha256`、`revised_family_sha256`、`goal`、`stage`、`constraints`、`resolution`，以及**每个变体一条逐字锚点**（锚点必须是该行 `user_input` 或历史里出现过的原文片段）。
3. **决定是否把这批接进正式准入。** `p3_revision` 的设计是：更正集本身只做获取检查（`admission_checked_pending_admission`），准入要另走一次队列筛查，并且「A new cohort needs its own pinned screening decision」——新批次需要自己的钉住筛查决定。
4. **关闭 `configs/p3_family_screen.json` 里那 32 条筛查记录**（如果第 1 步的复查通过）。该文件的 SHA-256 在 `p3_intake._deliveries()` 里被钉住（`511ea15833dc…`），改完要同步更新钉住值。**关闭记录必须由读过新内容的人做**，本侧没有代劳。

## 四、这份更正集没有覆盖到的部分

- **另外 4 个族**（`mvp-p3claude25-01` ～ `-28-01`，12 行）上一轮补齐、已经通过筛查，不在更正集里，保持原样。它们族内是混合模型（变体 1 是 MiniMax-M3.1-Flash、变体 2、3 是 MiniMax-M3），`p3_intake` 现有代码对这一族型已经放行。
- **澄清 3 条与高风险 3 条**不在更正集里（它们本来就没被隔离），仍独立存放，`risk_trigger=null`、`risk_review_status=not_assessed`。
- **GPT 侧**未动。

## 五、本轮没有做的事

- 没有改 `output/claude/` 下的任何首批文件。
- 没有改 `p3_intake.py`、`p3_guard.py`、`p3_blind.py`、`p3_revision.py`、`p3_dev_v2.py`、`configs/p3_*.json`。
- 没有降低筛查标准：`configs/p3_family_screen.json` 的 32 条记录一条都没动，只在本地副本上跑过一次机械筛查用于对照。
- 没有调用 JEV 教师，没有启动训练，没有读取冻结评测文本。
- 没有生成 Dev-v2，没有改正式数据分区。
- 没有推送远端。
