# JEV 单教师离线蒸馏 MVP

Track A 当前优先推进合成查询 → JEV 弱标签 → 质量筛选 → SFT → Qwen3-8B QLoRA → 冻结集评测。Track B 独立推进人工金标、外院数据、概率校准、论文与临床安全审核。负责人分别审批真实采集预算和 GPU 运行。

## 产物与验收

| 交付 | 可验证结果 |
|---|---|
| [冻结口径](policy.json)及[场景矩阵](scenario_matrix.json) | `jev-mvp-f1f6-v1` 采用 2026-12-02 裁定并保留上一版根策略的上下文和多诉求规则。模型输入只有 `user_input`、`history`、`context`。 |
| [合成批次](candidates/batches)及[通过校验的候选](candidates/validated.jsonl) | 14 批、1,200 条、400 族，四类提案各 270 条。候选由 Agent 逐条创作，每个语义族有三种独立措辞。提案供覆盖与分歧分析。 |
| [质量报告](reports/quality.json) | 1,080 条常规分类、60 条澄清、60 条高风险挑战。异常隔离 0，矩阵覆盖缺口 0。标签覆盖依据生成元数据，语义族以人工构造的场景为单位，尚无独立逐条复核。 |
| [教师采集](teacher.py) | [历史回放](reports/teacher_historical.json) 155 条有效且预测一致，1 条既有错误。[Mock Smoke](reports/teacher_mock_smoke.json) 5/5，[全量 Mock](reports/teacher_mock_full.json) 1,080/1,080，复用账本续跑新增 0 次。 |
| [独立硬标签导出](dataset.py) | [E1 数据包](data/E1)含 999 条真实训练标签、9 条开发、72 条冻结教师参考、60 条澄清、60 条高风险，训练、开发、评测语义族重叠 0。 [发布核验](data/E1/verification.json) · [Mock 回归基准](reports/sft_mock_export.json) |
| [冻结评测清单](eval/manifest.json) | 192 条输入，常规教师一致率分母最多 72，其余两类只报告输出分布。独立准确率待可匹配的独立参考。 |
| [训练与评测](TRAINING.md) | E0 原始 Qwen3-8B 短 Prompt，E1/E2/E3 分别约 1,000/4,000/8,000 条真实 JEV 标签。推理统一用同一基础权重的 NF4 配置。训练指令包含 20 个优化器步和正式两轮训练。 |

[离线验收记录](reports/offline_checks.md)记录了 37 项测试与实际集成结果。

## 从仓库根目录复现离线链路

```powershell
python -B -m distillation_mvp.validate
python -B -m distillation_mvp.dataset freeze-eval --input distillation_mvp/candidates/validated.jsonl --output-dir distillation_mvp/eval
python -B -m distillation_mvp.teacher audit-historical --input reports/jev_seed.jsonl reports/jev_context_v0.2.jsonl --report distillation_mvp/reports/teacher_historical.json
python -B -m distillation_mvp.teacher collect --mode mock --input distillation_mvp/candidates/smoke5.jsonl --ledger distillation_mvp/runs/teacher_mock_smoke.jsonl --report distillation_mvp/runs/mock_smoke_run.json --budget 5 --limit 5 --concurrency 1 --max-rate-retries 0
python -B -m distillation_mvp.teacher collect --mode mock --input distillation_mvp/candidates/validated.jsonl --ledger distillation_mvp/runs/teacher_mock.jsonl --report distillation_mvp/runs/mock_full_run.json --budget 1080 --concurrency 4
python -B -m distillation_mvp.dataset export --input distillation_mvp/candidates/validated.jsonl --ledger distillation_mvp/runs/teacher_mock.jsonl --frozen-eval distillation_mvp/eval/eval.jsonl --output-dir distillation_mvp/runs/sft_mock --test-source jev_mock
python -B -m unittest -v distillation_mvp.test_validate distillation_mvp.tests.test_teacher distillation_mvp.test_dataset distillation_mvp.tests.test_training test_pipeline
```

导出目录由清单保护。用相同输入可复验已有输出，切换账本或输入时用新的输出目录。Mock 产生 `teacher_fixture`，只有真实 JEV 账本中与政策和输入指纹匹配、原始返回与 `prediction` 一致的有效结果才晋级 `teacher_pseudo`。普通硬标签 SFT 无需教师概率或校准。跨规模复用同一冻结文件，加入新族时保留原评测输入及保留族。含歧义或高风险的候选不发给四分类教师，临床风险保持未审核。

## 真实采集授权与命令

E1 真实采集已收齐。Smoke 的 5 次请求计费 5 credits，扩量的 1,075 次请求均成功，零重试，计费 1,075 credits。合计 1,080 条有效预测。账本保留在本地 `runs/teacher_live.jsonl`，扩量报告为 `runs/live_e1.json`。发布包中的 `teacher_eval_reference.jsonl` 仅保留已验证的 `choice`、输入指纹和来源字段，供现有评测入口重用。下面保留各阶段的复现参数，下一执行点为 [20 步 GPU Smoke](TRAINING.md#本地校验与授权后训练)。

先申请 **5 次真实 HTTP 尝试，单并发，零重试**。五条是四类各一条，加一条携带历史的 ASR 样本。Windows 使用已配置环境变量，默认变量名 `JEVSTATION_API_KEY`。命令从环境取值，PowerShell 7（`pwsh`）传输层通过标准输入传递。集成环境按同一变量名映射 Secret。账本保存 HTTP 状态和脱敏的响应正文。连接中断等没有正文的结果记录传输状态。

以下命令在负责人明确同意这 5 次预算后执行。

```powershell
python -B -m distillation_mvp.teacher collect --mode live --input distillation_mvp/candidates/smoke5.jsonl --ledger distillation_mvp/runs/teacher_live.jsonl --report distillation_mvp/runs/live_smoke.json --budget 5 --limit 5 --concurrency 1 --max-rate-retries 0 --transport powershell --authorize-live
```

首批扩量的授权上限为 **1,100 次新增尝试**。Smoke 成功时有 1,075 个未采输入，最多余 25 次供限流后补试。新请求和重试均占次数上限，含 Smoke 的总上限为 1,105 次。账本汇总服务端报告的 credits，也可通过 `--cost-per-attempt` 与 `--cost-currency` 配置估价。本次观测为 1 credit/次。已完成的输入自动复用，网络结果不明的请求保留供核账。鉴权失败或余额不足会停止派发新请求，并发下已发出的请求仍可能返回。

```powershell
python -B -m distillation_mvp.teacher collect --mode live --input distillation_mvp/candidates/validated.jsonl --ledger distillation_mvp/runs/teacher_live.jsonl --report distillation_mvp/runs/live_e1.json --budget 1100 --concurrency 2 --max-rate-retries 2 --transport powershell --authorize-live
python -B -m distillation_mvp.dataset export --input distillation_mvp/candidates/validated.jsonl --ledger distillation_mvp/runs/teacher_live.jsonl --frozen-eval distillation_mvp/eval/eval.jsonl --output-dir distillation_mvp/runs/E1/data
```

E1 导出后，在具备 CUDA、训练依赖和同一 Qwen3-8B 本地快照的环境中申请单卡 **20 步、30 分钟墙钟上限**的 GPU Smoke。正式训练与模型推理预算根据实测单步用时和冻结集吞吐分别核定。 [完整训练及评测命令](TRAINING.md)
