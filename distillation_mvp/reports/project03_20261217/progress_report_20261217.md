# Project 03 进度报告 · 2026-12-17

角色：数据生产、数据质量与研究分析负责人 · 分支 `CLN_jev` · 基线 `398b898`
策略 `jev-mvp-f1f6-v1`（本轮未修改）· 真实 JEV 标注 0 · 正式新增训练数据 0

## 一、本轮做完的事

| 任务 | 状态 | 产出 |
| --- | --- | --- |
| Task 1 修复 24 个隔离族 | ✅ 完成 | `revisions/claude-v3/`（9 文件）+ `runs/.../inbox/claude/claude-r2/`（5 文件） |
| Task 2 独立跨模型审核 | ✅ 完成，108/108 回执 | `runs/.../joint-r1-20261216/e5c4/results/`、`gpt_cross_review_evidence.json` |
| Task 3 分歧归因 | ⚠️ 方法就绪，无真实分歧可归 | `divergence_attribution_report.md`（11 类互斥编码 + 演示验证） |
| Task 4 标注指南 | ✅ 建议稿，策略未改 | `annotation_guide.md`（PG-01～PG-06 规则候选 + 回归案例） |
| Task 5 Dev-v2 | ✅ 设计完成，未生成 | `dev_v2_scenario_matrix_refined.json`、`dev_v2_refinement_diff.json` |

## 二、关键数字

### Task 1　24 族更正

| 项 | 数值 |
| --- | ---: |
| 更正族 / 更正行 | 24 / 72 |
| 输入相对首批**发生变化**的行 | **72（全部）** |
| 输入相对首批未变的行 | **0** |
| 改写 user_input / history / tags | 35 / 4 / 2 |
| 复检：历史结构错误 / 近重复命中 / 精确重复 | **0 / 0 / 0** |
| 复检（本地关闭这 24 条筛查记录后）隔离族 | 8（**不在 followup 范围内**） |

根因是 claude-r1 的来源声明不实：20 行的输入与首批逐字相同，却统一标为 MiniMax-M3。本轮把这些行真正改写，族内三变体统一由 MiniMax-M3 写成，声明与事实一致。

### Task 2　独立跨模型盲审

| 项 | 数值 |
| --- | ---: |
| 发放 / 回执 | 108 / **108**，`issue_complete: true`，`missing_packets: []` |
| 与提案一致 | 108（分歧 0） |
| 审核模型 | **MiniMax-M3.1-Flash**（候选由 GPT-6 (Codex) 生成 → 跨模型） |
| 上下文隔离 | 每个审核上下文只读到自己分片的 `rules.json` 与 `items.jsonl` |
| 独立准确率 / 人工批准 / 可训练 | **null / 0 / 0** |

**协调会话没有冒充盲审。** 本会话此前已读过 GPT 侧提案与质量报告，因此由三个**全新上下文**完成审核；模型身份与文件访问范围从子代理会话记录逐条核验（三个上下文均为 MiniMax-M3.1-Flash，触碰的文件只有各自分片的两份）。

### Task 3　分歧归因

真实分歧 **0 条**（真实教师标注 0，`needs_human_review.jsonl` 真实轮次 0 行）。演示轮次 2 行仅验证流程。11 类互斥编码已定。

### Task 5　Dev-v2

| 项 | 数值 |
| --- | ---: |
| 族 / 行 | 34 / 102（triage 9、preconsult 9、info 8、other 8） |
| 补齐 subject / request / facts / constraints / variant_axis | **34 / 34** |
| 闸门编号 | `G1…G2…G3…G4…G2` → **`G1…G2…G3…G4…G5`**（重复的 G2 已修） |
| 签署版矩阵 | **未改动**，SHA-256 仍为 `a30f1a92…` |
| 实际生成 | **0 条** |

## 三、发现的问题

1. **来源声明不实（我的责任）。** claude-r1 声明 96 行全部为 MiniMax-M3，其中 20 行输入与首批逐字相同，实为 MiniMax-M3.1-Flash 所写。已用真正改写修正并留痕。
2. **我一度覆盖了 Codex 已提交的 `dev_v2_scenario_matrix_r2.json`。** 已从 git 还原，我的修订改用独立文件 `project03_20261217/dev_v2_scenario_matrix_refined.json`，两个文件不再抢同一路径。
3. **other 类的医疗词汇几乎为零。** Claude 侧 6/27、GPT 侧 1/25。策略 F1 最核心的一条线在数据上基本没教过。
4. **stage 与类别的确定映射仍在。** 准入后 Claude 侧 `stage=preconsulting` 9 条全部提议预问诊、缺 stage 的 21 条中 18 条提议选科。
5. **两轮联合验收对同一份筛查记录给出不同结果。** `joint-r1-20261216` 与 `replay-r1-20261216` 报 24 族隔离 / 144 条准入，`acceptance-20261216` 报 32 族隔离 / 120 条准入，而三者 `configs/p3_family_screen.json` 摘要钉住值相同（`511ea158…`）。这是 Codex 侧要澄清的状态分歧。

## 四、未解决的业务与风险问题

| 项 | 状态 | 需要谁 |
| --- | --- | --- |
| `mvp-p3claude14-01` 严重度一致性 | 已在 r2 对齐三条措辞，**保留"眼前发黑"原样，风险分流未作临床判定** | 有资质者复核 |
| 剩余 8 个隔离族的处置 | 不在 followup 范围 | Codex |
| 真实分歧归因 | 阻塞于付费 JEV 授权（144 credits，单价未核实） | Nayang 授权范围与费用 |
| 独立人工金标 | 0 条，**当前不存在任何业务准确率数字** | Nayang 授权 |
| 策略 PG-01/02/04/05/06 | 建议稿，核心策略版本未改 | Nayang 批准 |
| PG-03 提示词提取响应内容 | 标签无争议，响应需安全侧定规则 | 安全侧 |

## 五、需要 Codex 接手

1. 为 `claude-r2` **另建版本凭证并重跑全量筛查**（父包 `claude-r1`，不得沿用旧复核结果）。
2. 澄清第三节第 5 条的筛查记录状态分歧。
3. 出具第二复核人证据（`certify --reviews`，逐族理由 + 逐字锚点，审核者不得是作者）。
4. 更新 `configs/p3_family_screen.json` 及摘要钉住值（**关闭记录须由读过新内容的人做**，本侧未代为关闭任何一条）。
5. 评估 `project03_20261217/dev_v2_scenario_matrix_refined.json`：采纳后需重钉 `p3_dev_v2.MATRIX_SHA256` 并把路径指向新文件。

## 六、交付清单

| 路径 | 内容 |
| --- | --- |
| `distillation_mvp/tasks/generation-v1/revisions/claude-v3/` | 9 文件：五件套 + diff.md + revision_log.jsonl + sha256.json + handoff_to_codex.md |
| `distillation_mvp/runs/project-03/inbox/claude/claude-r2/` | 五文件收件箱 |
| `distillation_mvp/reports/project03_20261217/claude_r2_lineage.jsonl` | 72 行逐行血缘（首批 → r1 → r2） |
| `distillation_mvp/reports/project03_20261217/claude_r2_verification.json` | 两轮筛查复检结果 |
| `distillation_mvp/reports/project03_20261217/divergence_attribution_report.md` | 归因分类与流程 |
| `distillation_mvp/reports/project03_20261217/annotation_guide.md` | 标注指南补充与策略修订候选 |
| `distillation_mvp/reports/project03_20261217/dev_v2_scenario_matrix_refined.json` | Dev-v2 修订（34 族全字段，G5 修复） |
| `distillation_mvp/reports/project03_20261217/dev_v2_refinement_diff.json` | 相对 Codex r2 的逐族差异 |
| `distillation_mvp/reports/project03_20261217/gpt_cross_review_evidence.json` | 盲审回执与身份核验 |
| `scripts/build_claude_r2_correction.py`、`verify_claude_r2_correction.py`、`build_devv2_refine.py` | 生成与复检脚本 |

## 七、边界

本轮未修改 Codex 维护的核心模块，未降低筛查标准，未读取冻结评测文本，未调用付费 JEV，未启动训练，未伪造人工审核，未生成 Dev-v2 数据，未修改正式数据分区，未推送远端。策略版本 `jev-mvp-f1f6-v1` 未改。
