# 伪标签蒸馏分支（Qwen3-4B）

分支 `distill/jev-qwen3-4b-pseudo-label` · 起点 `51ac06d` · 策略 `jev-mvp-f1f6-v1`

**这个分支的目的：用伪标签把 JEV 的意图识别能力蒸馏进 Qwen3-4B。** 它从**没有三方教师标注**的库内状态切出，与三教师一致性实验完全分开：这条线只吃标签，不吃共识。

## 一、为什么在这里切

| | 状态 |
| --- | --- |
| 分支起点 | `51ac06d`，即本轮教师标注提交之前 |
| 库内是否已有三方标注 | **没有**。三方标注在 `codex/jev-gpt-v3-144` 分支和本机 `runs/` 树里，都不在本分支 |
| 本分支使用的标签 | E1 的 999 条**真实 JEV 线上教师标签** + 216 条**生成器提案伪标签** |
| 被明确排除的 | 三方共识标签、人工裁决、冻结评测原文 |

CLN_jev 分支原样保留，三教师一致性实验在那边做。

## 二、数据（尽可能复用已有资产）

`distillation_mvp/data/distill-v1/` 由 `scripts/build_distill_v1_dataset.py` 生成。

| 来源 | 行数 | 标签性质 | `label_state` / `teacher_source` |
| --- | ---: | --- | --- |
| `data/E1/train.jsonl` | 999 | **真实 JEV 线上教师标签**，逐字节复用 | `teacher_pseudo` / `jev_live` |
| `data/E1/dev.jsonl` | 9 | 同上，逐字节复用 | `teacher_pseudo` / `jev_live` |
| generation-v1 候选（GPT 108 + Claude 108） | 216 | **生成器提案伪标签** | `generator_pseudo` / `generator_proposal` |
| `data/E1/clarify.jsonl` | 3 | 原样复用 | — |
| `data/E1/high_risk.jsonl` | 3 | 原样复用 | — |

合计 **训练 1197 行 / 开发 27 行**，四类分布 train：选科 301、预问诊 297、院务 300、其他 299。

**两类标签在数据里是分开记的**：E1 的 999+9 行仍标 `teacher_pseudo`（真实教师），新增 216 行标 `generator_pseudo`（提案伪标签）。下游任何统计都能按 `label_state` 把两者分开，不会混淆。

### Claude 侧的版本解析

Claude 侧的候选有三代内容，更新者优先：

| 顺序 | 文件 | 内容 |
| --- | --- | --- |
| 1 | `revisions/claude-v3/review_queue.jsonl` | claude-r2 更正（24 族，修复情景漂移与历史结构） |
| 2 | `revisions/claude-v2/review_queue.jsonl` | claude-r1 更正（其中 8 族沿用到此） |
| 3 | `output/claude/review_queue-part2.jsonl` | 首批留置族的补齐（4 族） |
| 4 | `output/claude/review_queue.jsonl` | 首批原始（已被上述覆盖） |
| 5 | `supplements/gpt/review_queue-108.jsonl` | GPT 侧补齐后的完整 108 条 |

合计 216 条候选（108 GPT + 108 Claude），72 族。

### 冻结评测集

`distillation_mvp/eval/eval.jsonl` **原样不动**，192 条。构建脚本对每条候选做三重拦截：ID 撞冻结集、输入指纹撞冻结集、族撞冻结集，任何一条命中直接构建失败。

## 三、训练入口

`scripts/distill_train.py`。**`train_qlora.py` 没有被修改一行**——这条分支只是把数据装载器换掉了，而且只在显式传 `--allow-generator-pseudo` 时才换。

核心装载器 `train_qlora.load_tokenized_dataset` 只认三类来源：`teacher_pseudo` + `jev_live`、`human_reviewed` + `jev_live`、显式夹具。伪标签不在其中。本分支的做法是：

- 包装器只替换**数据装载器**，模型加载、LoRA 配置、优化器、Trainer、检查点、run spec 全部来自 `train_qlora` 原样；
- 因此**运行规格里的 `source_sha256` 与 Project 02 完全一致**，两次实验的差别只有数据；
- 包装器要求显式传 `--allow-generator-pseudo`，否则拒绝运行，并在开头打印本次准入的 `label_state` 清单。

**`train_qlora.py` 里那道"只准教师标签或人工裁决"的护栏在本分支之外依然有效**：它属于 CLN_jev，不受这里影响。

## 四、复现命令

```powershell
$py  = 'distillation_mvp/runs/project-02/env-03/Scripts/python.exe'
$snap = 'distillation_mvp/runs/project-02/asset-01/snapshots/1cfa9a7208912126459214e8b04321603b3df60c'
$rev  = '1cfa9a7208912126459214e8b04321603b3df60c'
$data = 'distillation_mvp/data/distill-v1'
$r    = 'distillation_mvp/runs/project-03/distill-v1'

# 1. 重建数据（指纹可复现）
python scripts/build_distill_v1_dataset.py

# 2. 数据与分词器闸门，不占显存
& $py -B scripts/distill_train.py --allow-generator-pseudo `
  --model $snap --revision $rev --local-files-only `
  --train "$data/train.jsonl" --dev "$data/dev.jsonl" --data-manifest "$data/manifest.json" `
  --max-length 256 --validate-only --tokenizer-report distillation_mvp/reports/distill_v1_tokenizer.json

# 3. 训练（与 Project 02 同一套超参，只换数据）
& $py -B scripts/distill_train.py --allow-generator-pseudo `
  --model $snap --revision $rev --local-files-only `
  --train "$data/train.jsonl" --dev "$data/dev.jsonl" --data-manifest "$data/manifest.json" `
  --max-length 256 --micro-batch-size 1 --gradient-accumulation 32 `
  --optimizer adamw_torch --gradient-checkpointing `
  --rank 16 --lora-alpha 32 --lora-dropout 0.05 --target-modules q_proj v_proj `
  --learning-rate 0.0001 --seed 20261118 --epochs 2 --save-steps 10 --logging-steps 1 `
  --output "$r/unit-01"

# 4. 冻结评测：底座 E0 与适配器 E1+
& $py -B -m distillation_mvp.evaluate --model $snap --revision $rev --quantization none --dtype bf16 `
  --input distillation_mvp/eval/eval.jsonl --manifest distillation_mvp/eval/manifest.json `
  --teacher-ledger distillation_mvp/data/E1/teacher_eval_reference.jsonl `
  --experiment E0 --output-dir "$r/ref-00"
& $py -B -m distillation_mvp.evaluate --model $snap --revision $rev --quantization none --dtype bf16 `
  --input distillation_mvp/eval/eval.jsonl --manifest distillation_mvp/eval/manifest.json `
  --teacher-ledger distillation_mvp/data/E1/teacher_eval_reference.jsonl `
  --experiment E1 --adapter "$r/unit-01" --output-dir "$r/ref-01"

# 5. 对照
& $py -B -m distillation_mvp.compare_runs --e0 "$r/ref-00/metrics.json" --e1 "$r/ref-01/metrics.json" --output "$r/summary.md"
```

## 五、这些数字能说明什么、不能说明什么

**能说明**：在同样的基座、同样的超参、同样的冻结评测下，加入 216 条提案伪标签的候选数据相对 Project 02 的 E1 有多少变化。

**不能说明**：
- **教师一致率不是业务准确率。** 冻结集里 72 条有 JEV 教师参考，评测报的是"学生与教师一致的比例"。独立人工金标为 0，`independent accuracy` 仍是 `null`。
- **伪标签不是教师标签。** 新增 216 行训的是生成器提案。提案与教师标签的一致率在本项目里只有 1000/1008（约 99.2%），这是候选池生成时的统计，不是这批数据在本分支的实测值。
- **本分支不产生任何可发布的训练标签。** `teacher_pseudo=0`、`human_approved=0`、`trainable=0` 的口径不因本分支而改变；本分支只做对照实验。

## 六、边界

- 没有调用付费 JEV，没有启动正式微调（本轮只跑到 `--validate-only` 数据闸门），没有修改冻结评测。
- 没有修改 Codex 维护的模块：`train_qlora.py`、`distillation_mvp/p3_*.py` 一行未动；新增的都是分支内的脚本与数据。
- 三方教师标注不在本分支产生，也不被本分支消费。
