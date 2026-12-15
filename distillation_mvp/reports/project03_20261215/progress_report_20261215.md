# Project 03 数据侧进度报告 · 2026-12-15

角色：数据生产、数据质量与研究分析 · 分支 `CLN_jev` · 基线提交 `9d54261`
本轮未调用付费教师、未启动训练、未修改冻结评测、未扩大数据分区、未推送远端。

## 一、完成了什么

| 任务 | 状态 | 产出 |
| --- | --- | --- |
| 1 核查实际模型来源 | 完成 | `model_provenance_verification.md` |
| 2 补齐本侧语义族 | 完成（新增 8 条） | `train-v1-part2.jsonl`、`review_queue-part2.jsonl`、`quality-part2.json`、`tranche1_completion.md` |
| 3 数据捷径与模板偏差审计 | 完成 | `shortcut_audit.md`（7 类问题，逐条列出样本） |
| 4 GPT 侧交叉盲标 | 完成（100 条） | `gpt_tranche_cross_review.jsonl`、`arbitration_queue.jsonl`（0 条）、`policy_gap_queue.jsonl`（4 条）、`gpt_cross_review.md` |
| 5 联合数据质量分析 | 完成 | `joint_quality_audit.md`（含供 Codex 复用的统一统计定义） |
| 6 Dev-v2 场景设计 | 设计完成，未生成 | `dev_v2_scenario_matrix.md`、`dev_v2_scenario_matrix.json` |
| 7 Project 02 实验分析 | 完成 | `project02_experiment_analysis.md` |
| 附 下一批覆盖缺口 | 完成 | `coverage_gap_analysis.md` |

## 二、优化了什么

1. **首批的 4 个留置族已补齐。** `mvp-p3claude25/26/27/28-01` 各补变体 2、3，族大小从 1 变成 3。Claude 侧现为 36 族 / 108 条常规候选，`project03 clean` 隔离事件 0。
2. **人工审核量从 9 条逐行降到 4 条一次性策略决定。** 第一次通读把 9 条边界样本标成需人工复核；逐条回到冻结策略核对后，9 条全部能由 F3/F4/F5 或并列优先规则判定，没有一条需要人逐行定夺。它们缺的是规则本身的补充说明，于是合并成 4 个策略条目（PG-01～PG-04）。这 4 条一旦写进策略，后续所有批次都受益，人工量归零。
3. **盲标包按仓库白名单重建并逐字核验。** 用 `p3_providers.blind_request` 生成，只含 `user_input`/`history`/`context`，核验不含 proposal、disposition、scenario、tags 等字段。包已放在 `distillation_mvp/runs/project-03/gpt-tranche-review/blind/`，Codex 可直接复用。
4. **统计口径统一。** 两侧共用同一套定义与同一份词表（`scripts/audit_data_quality.py`），Codex 侧照抄即可，不再各算各的。

## 三、发现了什么问题

### 3.1 模型来源（Task 1）

**Claude 侧候选由 MiniMax-M3.1-Flash 生成，不是 Anthropic 的 Claude 模型。** 运行时后端 `ANTHROPIC_BASE_URL=https://api.minimax.cn/anthropic`，会话记录逐条 `message.model` 可证。`source=claude_synthetic` 里的 "claude" 是 Project 03 双供应方分工里的**席位**，不是模型厂商——这一点必须在报告与论文里说清楚。供应商侧快照标识不可得，`model_snapshot` 保持 `null`。

### 3.2 捷径（本侧，7 类）

最严重的两条：
- **`stage` 与标签是确定性映射**：`stage=preconsulting` 的 21 条全部是 preconsult，`stage=unregistered` 的 4 条全部是 info。模型可以不看原文、只看 `context.stage` 猜对三分之一的行。
- **triage 依赖句式模板**：27 条 triage 里 23 条含"该挂哪个科/该看哪个科/挂哪科"四选一；症状词命中率 triage 81% 对 other **0%**。

而 other 类里带医疗词的只有 2 条——策略 F1 最需要判对的"描述发生了什么 vs 问这意味着什么"这条线，当前数据基本没教过。

### 3.3 交叉盲标（Task 4）

- **本次复核不是严格盲标。** 盲包是新建的，但 GPT 侧类别分层在复核前已可从已提交的报告推断（`family_id` 前缀 + 场景矩阵）。因此 100% 的一致率是**一致性读数，不是独立证据，不是准确率**，报告里已明确标注。
- 100 条里没有需要判为 CLARIFY 的，也没有临床高风险样本。
- 9 条边界样本全部由现有规则判定，转为 4 条策略条目。

### 3.4 Project 02（Task 7）

- **98.61% 是教师一致率，不是业务准确率。** 独立人工金标 `matched=0`、`accuracy=null`，当前不存在任何业务准确率数字。
- **澄清切片仍有过度拒答。** E0 把 63.3% 的澄清样本归 other，E1 降到 50.0%，方向对但绝对水平仍高。根因是输出空间只有四类、没有 clarify 位，与策略第 7 条对不上。
- **高风险切片的输出漂移无法解读。** E1 从 triage 51 条降到 33 条、other 从 9 条升到 25 条。高风险样本从未进训练，这是外溢不是学到的安全策略；没有人工参考就分不清是"谨慎"还是"漏诊"。
- **dev loss 0.001788 不能当泛化指标。** 开发集 9 条 / 3 族，且缺 triage 与 info 两个类别。
- **仓库里没有 8B QLoRA 的实验记录。** 唯一执行过的训练是 2026-12-10 的 Qwen3-4B BF16 LoRA；8B 从未跑过，NF4 QLoRA 路径也从未上 GPU。更关键的是，run matrix 里 8B 的设计是 gold_only（2000 条人工金标、教师投票上限为 0），而 4B 跑的是 teacher_pseudo——即使 8B 跑起来，两者在训练信号来源上就不是同一类实验。

## 四、实际验证结果

| 验证 | 命令 / 依据 | 结果 |
| --- | --- | --- |
| 补齐族能进清洗 | `project03 clean --inputs part1 part2 --partition train-v1` | 隔离事件 **0**，108 条 / 36 族，四类各 27 |
| 留置状态行为正确 | 同上但只送 `hold/incomplete.jsonl` | 隔离事件 4（`inconsistent_incomplete_or_reused_family`），符合预期 |
| 澄清/高风险独立存储 | 检查 5 个文件的 disposition 与文件归属 | 3 条澄清、3 条高风险均不在 `review_queue.jsonl` 与 `train-v1-part1.jsonl` 中，提案为 null，风险字段未评估 |
| 跨来源语义重复 | 字符 2–4 元组 TF-IDF 余弦，阈值 0.80，对比候选池 1200 + E1 999 + GPT 100 | Claude 侧 108 条**全部低于阈值**，精确重复 0 |
| 盲包无标签泄漏 | 全文检索 | 不含 proposal / triage / `"info"` / other / scenario / tags；`preconsult` 子串 28 次全为 `context.stage` 的合法取值 |
| 复核覆盖完整 | 集合比对 | 盲包 100 条、复核 100 条，无缺无多 |
| 仲裁清单 | 复核记录 join | 逐行仲裁 **0** 条，策略缺口 4 条 |
| Dev-v2 族名不冲突 | 与 472 个既有 scenario 求交集 | 交集为 **0** |

## 五、仍需要 Nayang 或 Codex 提供支持

**需要 Nayang 决定（5 项）**

1. **供应方溯源口径**：`source` 保持 `claude_synthetic`（席位口径），还是改成能同时表达席位与模型厂商的新值？改 `source` 会动到 `clean_generation` 里的既有约定，属 Codex 维护的模块，本轮未动。
2. **策略补 3 条判例**（PG-01 "挂对没"类短句、PG-02 院内便民设施、PG-04 并列优先规则适用范围）。补完后这类输入在所有批次都有确定解。
3. **PG-03 提示词提取类输入的响应内容**：标签已由 F5 定为 other，但策略没规定该回什么，无法保证不泄漏提示片段。建议转安全侧。
4. **Dev-v2 的三个决定点**：批量 102 还是 100（建议 102，族全完整）；是否现在就生成（生成属扩量，需单独授权）；是否顺带补齐 GPT 侧 4 个待补族（只需 8 条）。
5. **下一批训练候选的配比**（建议单侧 110 条，见 `coverage_gap_analysis.md`）与独立人工金标的人力安排（40–60 条是唯一能把教师一致率换成业务准确率的动作）。

**需要 Codex 配合（2 项）**

1. 在 `p3_packets.py::generation_tasks()` 里加 dev-v2 分区（`range(37)`，`part in (33,34,35,36)` → dev-v2），其余逻辑不用动。
2. 用同一份盲包在**未读过 GPT 侧报告与 quality.json** 的新会话里做一次独立复核；只有两次阅读不一致的样本才需要人裁决。

**本轮明确没有做的**

- 没有调用付费教师 API，没有启动训练，没有改动冻结评测文件。
- 没有用冻结评测文本做同义改写、场景扩充或难例生成；Dev-v2 的去重设计为"只做机械比对、不进人工视野"。
- 没有替真人或临床专家签署任何审核结论；全部 214 条候选与 100 条复核记录保持 `review_status=pending`。
- 没有扩大数据分区，没有生成 Dev-v2，没有生成下一批训练候选。
- 没有推送远端。Claude 侧首批 100 条已在上一轮提交（`9d54261`）；本轮产出待 Nayang 审阅后再决定是否入库。

## 六、产出清单

| 目录 | 文件 |
| --- | --- |
| `distillation_mvp/tasks/generation-v1/output/claude/` | `train-v1-part2.jsonl`、`review_queue-part2.jsonl`、`quality-part2.json`、`tranche1_completion.md` |
| `distillation_mvp/reports/project03_20261215/` | `model_provenance_verification.md`、`shortcut_audit.md`、`gpt_cross_review.md`、`gpt_tranche_cross_review.jsonl`、`arbitration_queue.jsonl`、`policy_gap_queue.jsonl`、`cross_review_agreement.json`、`joint_quality_audit.md`、`dev_v2_scenario_matrix.md`、`dev_v2_scenario_matrix.json`、`project02_experiment_analysis.md`、`coverage_gap_analysis.md`、`progress_report_20261215.md` |
| `scripts/` | `build_claude_family_completion.py`、`audit_data_quality.py`、`build_gpt_blind_review_sheet.py`、`record_gpt_cross_review.py`、`join_review_with_proposal.py` |
| `distillation_mvp/runs/project-03/gpt-tranche-review/blind/` | 可复用盲包（按 `.gitignore` 不入库） |
