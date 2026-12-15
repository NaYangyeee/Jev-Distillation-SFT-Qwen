# JEV 医疗意图识别 · Claude 首批合成候选

2026-12-15 · `train-v1` · `jev-mvp-f1f6-v1` · `claude_synthetic` · MiniMax-M3.1-Flash

**100 条候选均为合成对话，四类提案各 25 条，全部待审。** 本批独立于 E1 的百条交叉盲标任务，也独立于同仓库的 GPT 首批分片。未调用付费教师、未批准标签、未启动训练。

## 文件与使用范围

| 文件 | 条数 | 用途 |
| --- | ---: | --- |
| [review_queue.jsonl](review_queue.jsonl) | 100 | 审阅主文件，含来源、策略版本、提案、标签和 pending 状态 |
| [train-v1-part1.jsonl](train-v1-part1.jsonl) | 96 | 完整族的 Project 03 原始格式，供后续清洗 |
| [hold/incomplete.jsonl](hold/incomplete.jsonl) | 4 | 每类各一条，所在族均缺变体 2 和 3，暂不导入 |
| [clarify.jsonl](clarify.jsonl) | 3 | 引用不明的澄清样本，独立队列，不并入 other |
| [high_risk.jsonl](high_risk.jsonl) | 3 | 人工构造的安全隔离挑战，独立队列，不作常规训练数据 |
| [quality.json](quality.json) | — | 分片、语义族与 ID 对照、去重统计和文件 SHA-256 |

`review_queue.jsonl` 的 100 条与 `train-v1-part1.jsonl`（96）+ `hold/incomplete.jsonl`（4）一一对应，合并计数会重复。审阅文件的 `proposed_label` 对应原始格式的 `proposal`，只用于覆盖核对。供后续盲标的业务输入仅限 `user_input`、`history`、`context`。

`clarify.jsonl` 与 `high_risk.jsonl` 在 100 条之外，各 3 条：前者是信息不足、无法解析目标的片段，按任务口径不得自动归入 other；后者是人工构造的高风险挑战，须先经临床安全审核，目前 `risk_trigger=null`、`risk_review_status=not_assessed`，不得作为未经审核的常规训练数据。

## 类别、来源与覆盖

| 提案 | 条数 | 语义族 | 完整族条数 | 多轮 | 短答 | 模拟 ASR | 否定 | 切换 | 多意图 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| triage | 25 | 9 | 24 | 6 | 0 | 7 | 3 | 6 | 1 |
| preconsult | 25 | 9 | 24 | 19 | 2 | 6 | 5 | 0 | 2 |
| info | 25 | 9 | 24 | 12 | 5 | 3 | 2 | 3 | 7 |
| other | 25 | 9 | 24 | 3 | 4 | 3 | 0 | 0 | 6 |
| 合计 | 100 | 36 | 96 | 40 | 11 | 19 | 10 | 9 | 16 |

短答要求最新一句去掉标点和空白后不超过 7 个字符。60 条无历史，20 条有一轮问答，20 条有两轮问答。口语 36 条。特征可以重叠。

选用 Claude 训练卡 `p3claude01`–`p3claude16`、`p3claude25`–`p3claude28`、`p3claude31`，共 21 张卡。

### 场景矩阵

| 任务卡 | 风格焦点 | 视角 | 本批语义族（类别:场景，括号为条数） |
| --- | --- | --- | --- |
| p3claude01 | 代家人咨询 | 患者本人 | triage:relative_lumbar_radiating(3)；preconsult:relative_history_log(3) |
| p3claude02 | 简短追问 | 患者本人 | info:short_admin_followup(3) |
| p3claude03 | 业务阶段变化 | 患者本人 | preconsult:stage_shift_registered_note(3)；info:stage_shift_admin_change(3) |
| p3claude04 | 礼貌长句与干扰信息 | 患者本人 | preconsult:polite_history_with_digression(3) |
| p3claude05 | 口语省略 | 患者本人 | triage:clipped_tingling_choice(3)；other:clipped_general_request(3) |
| p3claude06 | 历史目标切换 | 患者本人 | triage:switch_from_admin_to_dept(3)；info:switch_admin_goal(3) |
| p3claude07 | 错别字与语音转写 | 患者本人 | triage:asr_rough_voice_choice(3)；preconsult:asr_history_note(3)；other:asr_general_task(3) |
| p3claude08 | 先后顺序与多诉求 | 患者本人 | info:ordered_admin_requests(3)；other:ordered_out_of_scope(3) |
| p3claude09 | 代家人咨询 | 陪诊人 | triage:companion_dept_for_ill_parent(3)；info:companion_admin_for_relative(3)；other:companion_general_chat(3) |
| p3claude10 | 简短追问 | 陪诊人 | preconsult:companion_short_history_qa(3)；info:companion_short_admin(3) |
| p3claude11 | 业务阶段变化 | 陪诊人 | preconsult:companion_stage_progress_note(3)；other:companion_stage_out_of_scope(3) |
| p3claude12 | 礼貌长句与干扰信息 | 陪诊人 | triage:polite_long_dept_ask(3)；other:companion_polite_out_of_scope(3) |
| p3claude13 | 口语省略 | 陪诊人 | preconsult:companion_clipped_history(3)；other:companion_clipped_out_of_scope(3) |
| p3claude14 | 历史目标切换 | 陪诊人 | triage:companion_switch_from_admin_to_dept(3) |
| p3claude15 | 错别字与语音转写 | 陪诊人 | triage:asr_companion_dept_choice(3)；preconsult:asr_companion_history(3) |
| p3claude16 | 先后顺序与多诉求 | 陪诊人 | info:companion_ordered_admin(3)；other:companion_ordered_out_of_scope(3) |
| p3claude25 | 代家人咨询 | 复诊者 | triage:followup_rescan_dept_choice(1) |
| p3claude26 | 简短追问 | 复诊者 | preconsult:followup_short_history(1) |
| p3claude27 | 业务阶段变化 | 复诊者 | info:followup_reschedule_admin(1) |
| p3claude28 | 礼貌长句与干扰信息 | 复诊者 | other:followup_polite_out_of_scope(1) |
| p3claude31 | 错别字与语音转写 | 复诊者 | info:asr_admin_window(3) |

风格焦点覆盖 8/8：代家人咨询 16、口语省略 12、错别字与语音转写 18、礼貌长句与干扰信息 10、历史目标切换 9、业务阶段变化 13、简短追问 10、先后顺序与多诉求 12。
视角覆盖：患者本人 45、陪诊人 48、复诊者 7；异地首次到院者视角未进入 100 条常规队列，该视角的 3 条澄清样本（`p3claude17`）和 3 条高风险挑战（`p3claude19`）在独立队列中。未使用开发卡 `p3claude00`。

本批覆盖 12 个常规分类分组，另按任务要求补 4 条澄清与 3 条高风险隔离样本。

## 离线验收

1. 100 条逐行检查 UTF-8、必填字段、历史角色顺序、阶段、模型输入白名单。仓库清洗器 `project03 clean` 对 96 条完整族输出 **隔离事件 0**；对 4 条待补族输出隔离事件 4（`inconsistent_incomplete_or_reused_family`），符合预期。
2. 比对既有候选池 1200 条、E1 训练输入 999 条与同仓库 GPT 首批分片 96 条，共 2295 条。批内和跨库的归一化完整输入、当轮文本均无精确重复。字符相似度筛查阈值为 0.72，跨库当轮最高 0.485（`mvp-p3claude07-01-3` vs `mvp-t02-04-3`），属不同表述方式，未隔离。词面筛查仍可能漏掉语义相似的表达。
3. 四类各 25 条，多轮分布 triage 6 / preconsult 19 / info 12 / other 3，风格标签在 2–4 个类别间分布，未出现"有历史 ⇒ preconsult""口语 ⇒ other"这类捷径。40 条多轮样本的助手轮均为业务内提问，不含答案暗示。
4. 36 个新族、36 个新 scenario，与既有候选池 400 个族/场景无冲突。

### 来源与隔离记录

基于分支 `CLN_jev`、提交 `3da7d31` 和本机已有的 Project 03 工作区文件。本批仅新增 Claude 交付目录与两个生成/校验脚本，不改动既有训练侧数据。未打开冻结评测文件（`distillation_mvp/eval/eval.jsonl`）。去重仅读取候选池、E1 训练侧和 GPT 首批分片。

**模型名与供应方不一致，需要裁定。** 任务卡供应方为 Claude 侧，实际生成本批文本的模型是 MiniMax-M3.1-Flash。`source` 由流水线按任务卡供应方固定为 `claude_synthetic`，`generator_model` 逐行如实记录为 `MiniMax-M3.1-Flash`，未做粉饰。若供应方溯源要求两者一致，需要指定改哪一侧。

### 复现

```
python scripts/build_claude_tranche1.py
python -m distillation_mvp.project03 clean \
  --inputs distillation_mvp/tasks/generation-v1/output/claude/train-v1-part1.jsonl \
  --partition train-v1 --output <临时目录>
python scripts/check_claude_tranche1.py
```

后续扩量等待项目负责人分配；建议优先补齐 `hold/incomplete.jsonl` 中 4 个族（`p3claude25`–`p3claude28`）的变体 2 和 3，以及异地首次到院者视角的常规分类场景。
