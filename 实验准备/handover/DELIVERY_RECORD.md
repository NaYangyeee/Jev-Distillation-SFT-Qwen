# 第二标注者交付记录（N.1）

日期 2026-12-04　分支 `CLN_jev`　口径 `care-prep-v1`

## 交付内容

本目录是交给第二位独立标注者的**全部材料**。除此之外不提供任何其他文件。

| 文件 | 用途 | 字节 | SHA-256 |
|---|---|---:|---|
| `annotation_you.v1.jsonl` | 该标注者自己的盲标包 | 101381 | `94a91e77fbb2c095df9ffdfe6bce6a820fe3099f9fcc9e639a9fc8f872697823` |
| `SECOND_ANNOTATOR_BRIEFING_ZH.md` | 规则说明（只含规则，不含样例裁决） | 1494 | `f905de2625ebd64744c62aef9e3096820aae1e601cd9616849c3ca434967b6f5` |

标注包与仓库内 `实验准备/data/annotation_you.v1.jsonl` **字节完全一致**，
SHA-256 与交接时（2026-11-24）的版本相同，即该文件自交接以来未被任何人填写。

## 泄露检查

交付前对说明书做了机器检查：

- 候选原句（长度 ≥ 8 字，共 104 条）出现在说明书中的：**0 条**
- 历史对话轮次（长度 ≥ 10 字）出现在说明书中的：**0 条**
- 说明书含"用户说 → 标签"样例答案表：**否**

说明书按其自身说明区分了两类材料：带样本裁决的内部指南、论文结果、审计报告
和另一侧标注**只用于后续仲裁**，不随盲标包交付。

## 未交付的材料（以及原因）

| 材料 | 未交付原因 |
|---|---|
| `实验准备/ANNOTATION_GUIDE.md` | 含样本裁决与已裁定的边界案例，属仲裁材料 |
| `实验准备/decisions/first_pass_nayang.v1.json` | 娜样侧首遍答案 |
| `实验准备/decisions/review_nayang_v2.v1.json` | 娜样侧复核结论与理由 |
| `实验准备/data/annotation_nayang.v1.jsonl` | 另一侧标注 |
| `实验准备/reports/*`、`docs/paper/*` | 含标签分布、一致率、论文结果 |
| 教师响应与概率向量 | 含生成器提案标签，会泄露答案 |
| 语义簇清单 | 标明了哪几条是易混样本 |

## 提交时必须一并提供

按口径要求，第二标注者提交时需附：

1. **真实标注者代号**（用于 `annotators` 字段，必须与 `--left-name` 一致）；
2. **标注日期**；
3. **材料接触声明**：是否看过旧版说明、教师输出、候选提案、项目首遍标注或其他答案；
   接触过的话写明范围与时点，由负责人决定哪些记录可以计入盲标一致性；
4. 自己的 `annotation_you.v1.jsonl`（保持 `review_status=pending`、`risk_trigger=null`）；
5. 自己编写并自行标注的 22 条新场景，**只交场景与自己的标签，不要把标签发给对方**。

## 接收与归并

标注者交回后按下列顺序处理，出处参数必须真实：

```powershell
cd 实验准备
python -B merge_annotations.py `
  --candidates data/candidates.canonical.jsonl `
  --left  data/annotation_you.v1.jsonl `
  --right data/annotation_nayang.v1.jsonl `
  --output ../reports/local_runs/<run_id>/merged `
  --left-name  <第二标注者真实代号> `
  --right-name agent-as-nayang-primary-2026-12-02 `
  --left-source  human `
  --right-source agent
```

**两侧来源必须如实声明。** 娜样侧首遍由 AI agent 在负责人指示下执行，
出处是 `agent-as-nayang-primary-2026-12-02`，因此 `--right-source` 必须是 `agent`。
若把它声明为 `human`，合并会把两份**同源**判断当作两份独立人工证据，这是伪造。
合并脚本对 `human` 侧还会校验 `annotators` 字段与 `--left-name` 一致。

在两侧都声明为 `human` 之前，合并结果里 `human_approved` 必然为 0，
一致票会落入 `independent_human_review_required` 并保留待审——这是预期行为，不是故障。

## 22 条新场景的接收要点

- 每条一个**新场景族**（新的 `family_id`），不得与现有 156 条换词重说；
- 配比 4 triage / 4 preconsult / 4 info / 10 other；
- 娜样侧的 22 条在 `实验准备/data/new_scenarios_nayang.v1.jsonl`，
  那是**质量标准的样例**，不是可抄的答案；
- 新场景进入正式试标前，必须与现有候选一起做语义族检查，否则同族跨分区会泄漏。
