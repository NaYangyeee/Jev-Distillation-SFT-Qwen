# Jev-Distillation-SFT-Qwen · Nayang 交接仓库

中文医院四类意图路由的数据蒸馏与实验准备。交接日期：2026-11-24。

**Nayang 是项目负责人。** 当前进展和下一项可执行工作从[技术交接](docs/AGENT_HANDOFF.md)恢复。

## 从哪里开始

| 读者 | 入口 |
|---|---|
| Nayang本人 | [从零理解与接手](docs/NAYANG_START_HERE_ZH.md) |
| Codex 接手或继续推进 | [长期规则](AGENTS.md) · [jev-project-advance](.agents/skills/jev-project-advance/SKILL.md) · [当前任务](docs/paper/任务分工表_下一轮.md) |
| 研究准备与仲裁 | [内部标注指南](实验准备/ANNOTATION_GUIDE.md) · [命令手册](实验准备/RUNBOOK.md) · [历史实验矩阵](实验准备/TASK_MATRIX.md) |
| **第二位标注者** | **[任务说明书](实验准备/SECOND_ANNOTATOR_BRIEFING_ZH.md)** → 拿 `实验准备/data/annotation_you.v1.jsonl` |
| 核对进度的人 | [技术交接和最新进度](docs/AGENT_HANDOFF.md)、[决策记录](实验准备/reports/lead_decisions_20261202.md)、[研究就绪状态](实验准备/reports/readiness.json) |
| 接着调用Jev | [凭据和手动批次说明](docs/CREDENTIALS.md) |
| 在本机跑脚本 | [环境注意事项](docs/ENVIRONMENT_NOTES.md) |

## 论文与进度文档（2026-12-02）

| 文档 | 内容 |
|---|---|
| [IEEE论文初稿 v0.3](docs/paper/IEEE_draft_v0.3.md) | 双栏稿；含候选池结构、教师参考审计、标注协议与首轮标注状态 |
| [进度报告](docs/paper/进度报告_20261202.md) | 看板、关键数字口径、阻塞清单 |
| [数据核验与候选台账](docs/paper/数据核验与候选台账_20261201.md) | 候选池结构、语义簇、教师参考审计明细 |
| [任务分工表](docs/paper/任务分工表_下一轮.md) | 娜样 × 第二标注者 × 模型 的分工 |
| [负责人决策记录](实验准备/reports/lead_decisions_20261202.md) | 每条边界裁定与依据 |
| [Word 版本](docs/paper/word/) | 与 Markdown 同内容的 .docx，附 `.docx.bin` 原文副本与 SHA-256 清单 |

同一轮的机器可读产物在 `实验准备/reports/` 与 `实验准备/decisions/`：
`candidate_ledger.v1.json`、`duplicate_review_queue.v1.jsonl`、`teacher_reference_audit.v1.json`、
`first_pass_application.v1.json`、`semantic_clusters.v1.json`、`first_pass_nayang.v1.json`。

## 目标

| 标签 | 负责的业务 |
|---|---|
| triage | 按症状或就医目的选择科室 |
| preconsult | 见医生前收集、补充和整理病史 |
| info | 医院位置、流程、挂号、收费、停车等行政服务 |
| other | 范围外，进入固定说明/拒答处理器 |

CLARIFY和ESCALATE是独立动作，不是第五、第六个主标签。信息不足时可以先澄清，医疗风险由独立审核过的规则处理。

## 状态与离线启动

当前数据、调用与训练状态见[技术交接](docs/AGENT_HANDOFF.md)和带日期的[进度记录](docs/paper/进度报告_20261202.md)。2026-11-24 的交接数字保存在[历史快照](docs/HANDOFF_STATUS_20261124.json)。

首次运行按[环境说明](docs/ENVIRONMENT_NOTES.md)准备 CPU 依赖。离线命令和新运行目录见 [Skill 的验证步骤](.agents/skills/jev-project-advance/SKILL.md#3-实施和离线验证)。

## 材料结构

- 根目录代码/config/data/reports：已跑通的工程管线、候选、历史教师响应与开发报告。
- `实验准备/`：统一研究协议、最新标注包、校准/统计/主动选样工具、原始研究稿与文献审计。
- `business_context/hgdoctor_intent_snapshot/`：原业务意图模块的只读源码快照，供理解现状。
- `archive/originals/`：用户提供的原始研究ZIP与综述。
- `archive/prior_deliveries/`：旧交付包，保留历史，不作为最新执行入口。
- `audit/UPLOAD_MANIFEST.json`：本次上传范围、逐文件指纹和恢复说明。

旧机器的C:/F:路径只是取证位置，不是接手环境的依赖。原根README保留为[README_LAB_LEGACY.md](README_LAB_LEGACY.md)。

## 从新会话接续工作

在此仓库打开 Codex 会话，输入 `$jev-project-advance 继续推进。` 如果本机技能列表暂未出现该项，可直接请求读取 `.agents/skills/jev-project-advance/SKILL.md` 后继续，现场情况见[环境说明](docs/ENVIRONMENT_NOTES.md)。

任务顺序、交付人与验收依据以[任务分工表](docs/paper/任务分工表_下一轮.md)为准。标注者独立提交前使用各自的盲标包。工程里程碑和论文目标的说明留在[实验任务设计](实验准备/TASK_MATRIX.md)。

## 凭据

Jev密钥使用仓库Actions Secret `JEVSTATION_API_KEY`，不放Git历史。通过手动工作流提供有限预算调用；本地调用时自行配置环境变量。详情见[说明](docs/CREDENTIALS.md)。

根目录没有自动发布或自动消耗Jev额度的脚本入口。训练脚本是后续工具，安装准备依赖不会下载模型或启动训练。
