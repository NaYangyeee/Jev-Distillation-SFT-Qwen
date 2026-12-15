# JEV 医疗意图识别 · Claude 首批语义族补齐

2026-12-15 · `train-v1` · `jev-mvp-f1f6-v1` · 补齐首批留置的 4 个语义族

**新增 8 条候选（4 个族 × 变体 2、3），全部 pending。本轮除补齐外未扩量。** 未调用付费教师、未批准标签、未启动训练、未修改已交付的候选文件。

## 一、为什么是 8 条

首批交付时每类 25 条（`review_queue.jsonl` 100 条），其中 4 个族只写了变体 1，放在 `hold/incomplete.jsonl`。Project 03 的 `clean_generation` 以族为单位拒收变体不足 3 条的族，因此这 4 个族当时无法进入清洗。

| family_id | 提案 | scenario | 已有 | 新增 |
| --- | --- | --- | ---: | ---: |
| `mvp-p3claude25-01` | triage | `followup_rescan_dept_choice` | 1 | 2 |
| `mvp-p3claude26-01` | preconsult | `followup_short_history` | 1 | 2 |
| `mvp-p3claude27-01` | info | `followup_reschedule_admin` | 1 | 2 |
| `mvp-p3claude28-01` | other | `followup_polite_out_of_scope` | 1 | 2 |

补齐后四个族各 3 条变体，`family_id`、`scenario`、`disposition`、`proposal` 均保持不变，核心用户诉求不变。

## 二、文件

| 文件 | 条数 | 说明 |
| --- | ---: | --- |
| [train-v1-part2.jsonl](train-v1-part2.jsonl) | 12 | 这 4 个族的完整内容（变体 1 复制 + 变体 2、3），Project 03 原始格式 |
| [review_queue-part2.jsonl](review_queue-part2.jsonl) | 12 | 审阅视图，`proposed_label` + `review_status=pending` + `risk_trigger=null` + `risk_review_status=not_assessed` |
| [quality-part2.json](quality-part2.json) | — | 条数、覆盖、SHA-256 与生成模型拆分说明 |

**既有候选文件未被覆盖**：`train-v1-part1.jsonl`、`review_queue.jsonl`、`hold/incomplete.jsonl`、`clarify.jsonl`、`high_risk.jsonl` 与首批报告均未改动。

`hold/incomplete.jsonl` 保留为首批的历史记录。清洗时请只用 `train-v1-part1.jsonl` + `train-v1-part2.jsonl` 两个输入，不要与 `hold/incomplete.jsonl` 一起送入，否则变体 1 会被判重复。

## 三、变体写法

四个族的变体 2、3 都换了叙述方式，不是同义词替换：

- **`mvp-p3claude25-01`（triage，为母亲复查选科）**
  - 变体 1（首批）：*我妈上次那个片子说要复查，她自己拿不准该挂哪个科，是回原来那个大夫那儿看还是重新选*
  - 变体 2：改成"大夫说让过一个月再来一趟"的时间叙述 + "接着挂原来的还是要重新挑一个"
  - 变体 3：压缩成省略句 *复查挂哪个科，我妈自己也不清楚，怕挂错了还得重新排*
- **`mvp-p3claude26-01`（preconsult，复诊记录补充）**
  - 变体 1（首批）：助手问"和上次比有什么变化" → *比上次好些，但还是断断续续。*
  - 变体 2：助手改问"跟上次比这次的情况怎么样" → *轻多了，昨天基本没感觉。*
  - 变体 3：助手改问"这次的症状和上次比有变化吗" → *轻了不少，就是还没完全好利索。*
- **`mvp-p3claude27-01`（info，改约复诊号）**
  - 变体 1（首批）：*上次那个号我想改到下周三，实在改不了的话能不能退掉重约一个*
  - 变体 2：长句、礼貌、条件式三段（改期请求 + 不能改的备选）
  - 变体 3：先讲不懂改期，再给约束条件（只有下周三有空），把退号重约放在后半句
- **`mvp-p3claude28-01`（other，陪同复诊时打听养老院）**
  - 变体 1（首批）：*你们这边附近有没有适合老人住的养老院推荐？…她一直念叨着想换个地方。*
  - 变体 2：去掉"推荐"，改成"想换个地方住一阵子"
  - 变体 3：改成"帮忙打听一下…想先了解了解情况"

## 四、生成模型与族级标识

变体 1 写于 MiniMax-M3.1-Flash 段，变体 2、3 写于 MiniMax-M3 段。Project 03 要求同一语义族的 `generator_model` 一致，因此这 4 个族在族级使用合并标识 `MiniMax-M3.1-Flash+MiniMax-M3`，逐项拆分记录在 `quality-part2.json` 的 `generator_model_variants`。详见 [模型来源核验报告](../../../reports/project03_20261215/model_provenance_verification.md)。

## 五、验证

```
python scripts/build_claude_family_completion.py
python -m distillation_mvp.project03 clean \
  --inputs distillation_mvp/tasks/generation-v1/output/claude/train-v1-part1.jsonl \
           distillation_mvp/tasks/generation-v1/output/claude/train-v1-part2.jsonl \
  --partition train-v1 --output <临时目录>
```

结果：**隔离事件 0**，108 条（36 族 × 3），triage/preconsult/info/other 各 27 条。

若只送 `hold/incomplete.jsonl`，隔离事件为 4，原因 `inconsistent_incomplete_or_reused_family`——这正是留置状态应有的行为。

## 六、澄清与高风险的独立存储复核

复核结果：满足独立存储要求。

| 检查项 | 结果 |
| --- | --- |
| 澄清样本是否并入 other | 否。`clarify.jsonl` 独立成文件，3 条，`proposed_label=null`，`disposition=clarify` |
| 高风险样本是否混入常规训练数据 | 否。`high_risk.jsonl` 独立成文件，3 条，`proposed_label=null`，`disposition=high_risk`，`risk_trigger=null`，`risk_review_status=not_assessed` |
| 是否出现在 `review_queue.jsonl`（100 条） | 否。该文件只含 classify 提案 |
| 是否出现在 `train-v1-part1.jsonl`（96 条） | 否。该文件只含 classify 提案 |
| 流水线是否分队列输出 | 是。`clean_generation` 按 disposition 分成 `classify.jsonl` / `clarify.jsonl` / `high_risk.jsonl` 三个文件 |
| 标签是否被污染 | 否。澄清样本未出现在任何 propose 为四类的行中 |

样本内容也复核过：3 条澄清是"上次那个问题说不清"式的引用不明，3 条高风险是到院后突发改变（面瘫、胸口压榨、服药后皮疹伴气促），均属人工构造，未混入常规队列。

## 七、后续

- 首批 Claude 侧候选现为 108 条常规分类候选（36 族）+ 3 条澄清 + 3 条高风险，全部 pending。
- 扩量与 Dev-v2 需 Nayang 分配，本轮未做。
