# Project 03 联合验收与离线重放

2026-12-16 · 策略 `jev-mvp-f1f6-v1` · 版本 `p3-intake-v3-e5e658558d38`。本页适用于 generation-v1 的常规合成候选。E1 旧试验与历史盲包仍保留各自的入口。

## 从干净仓库重放

远端核验基线为 `fba0e470146004e363dae7076804eeaeb101a67d`。修订数据在本地已有提交 `b1aa8c920c5022b64df19d213756566514be8321`。先在基线的干净副本应用已核对指纹的 offline-overlay.zip，或使用包含修订和工程清单的完整源树。不要把覆盖包解压到有未提交修改的工作区。Python 3.11，以下命令在仓库根目录执行。每次指定不存在的新目录。

```powershell
$r = 'distillation_mvp/runs/project-03/replay-local-01'
python -B -S -X utf8 -m distillation_mvp.p3_offline --current --output $r
python -B -S -X utf8 -m distillation_mvp.p3_jev verify --input "$r/intake/admitted.jsonl" --plan "$r/jev"
python -B -S -X utf8 -m distillation_mvp.p3_revision followup --output "$r/repair"
```

维护者有两个 Git 对象及本地工程文件时可执行下列干净复现测试。脚本在临时目录用白名单提取归档，核对原始 SHA-256，在无第三方库、无教师密钥的子进程里执行测试和重放。不依赖旧 runs、混合池、开发集或评测原文。不同发行的匿名票据与审核结果不作逐字节比较。

```powershell
python -B -S -X utf8 scripts/verify_project03_release.py --current --reference $r --output distillation_mvp/runs/project-03/clean-local-01
```

## 接收与隔离

1. v1 使用三份固定凭证。v2 单独核对 GPT 补件、四条重复首变体及八个新 ID。v3 先重建 v2 的 32 族原始问题和请求摘要，再对照 `tasks/generation-v1/revisions/claude-v2` 内部版本 `claude-r1`。旧收件与凭证均只读。
2. `p3_revision request` 用于重放原 32 族请求。原始五文件收件箱可用 `inspect` 校验。逐族证据见 `configs/claude_r1_review.jsonl`，96 个引文均回连具体变体。`certify` 还会比较收件箱与归档、原始分片、96 条逐行日志、32 条变更及复核。每次重放都重新计算 `configs/claude_r1_receipt.json`，并与固定指纹比较。接收凭证仅证明接收与检查过程。
3. `intake/manifest.json` 记录输入、输出与渠道统计。`quarantine.jsonl` 含逐族原因，`quarantined_rows.jsonl` 只供排障。按主体、目标、阶段、关键约束检查，任何一条存在问题全族暂缓。20 条输入完整复用但变更生成模型的声明需逐行澄清。跟进使用 `followup.json` 的 24 族范围，禁止覆盖 r1 或沿用旧复核结果。保留旧输入须保留原始来源，新的混合来源版本须逐行验真并单独登记。
4. 216 条中 144 条进入离线池，72 条隔离。pending_review 是准入子集的后续状态，全部 216 条的 review_status 仍为 pending。额外 3 条澄清与 3 条高风险保存在独立文件中。留出样本按 201 条索引元数据、输入与场景摘要隔离。与 E1 999 条及本批做规范化精确查重和单轮、对话二元字符 Dice 检查，阈值 0.80。该检查不证明语义唯一或临床安全。

## 盲审交接

每次重放都生成新随机包。协调者保管 e5c4 与 a0d3 目录以及 private 映射。只将 public 下的一个随机子目录以中性位置交给一个全新上下文。仅允许使用该目录的 rules.json 和 items.jsonl。不得提供工作区、路径前缀、生成报告、提案、标签分布、族名或场景映射。禁止使用见过原任务或答案的上下文。各包 ID 随机且顺序打散，回执不可跨包复用。审核上下文隔离和模型身份需另核验。

每份回执为 `<随机目录名>.json`。只含 packet_sha256、reviewer_model 和 answers。每个答案只含原 id、prediction、disposition。classify 要求一个合法类别，clarify 或 high_risk 要求 prediction 为 null。将同一发行的全部回执放入该发行的 returns 目录后执行以下命令。不得对未返回的包补答案。

```powershell
python -B -S -X utf8 -m distillation_mvp.p3_blind collect --candidates "$r/intake/reviewable.jsonl" --packet "$r/e5c4" --results "$r/e5c4/returns" --output "$r/e5c4/results"
```

原 GPT 100 条的可见提案复核仅作历史记录。GPT 108 条同模型独立上下文检查单列。新 GPT 108 条跨模型包等待 MiniMax 审核。Claude 渠道实际生成模型为 MiniMax 系列，合规的 36 条已有 GPT 独立上下文复核。Agent 一致率不能当作准确率、教师共识或人工金标。JEV、GPT、Claude 三教师必须分别留有可验证的原始响应。分歧交 Nayang 有理由裁决。未决、无有效来源、模拟和隔离样本都不得发布。

## 预算、实验和开发集

- experiments/pending.jsonl 索引到 jev/smoke.jsonl 与三个批次。5 条冒烟加 50、50、39 条，互不重叠。按 E1 历史每次 1 credit，估计 144 credits。实际单价及货币未确认，授权次数为 0。冒烟和扩量分别审批。
- 先核对输入和计划指纹。正式批准后才建立本版本专属的追加式账本。仅复用同 ID、输入、策略、模型版本和有效响应均一致的结果。中断时先执行 verify 和 audit。请求未闭合或扣费不明时停下对账。逐批按剩余授权续跑，禁止换账本重发。rehearsal 只使用临时模拟账本。
- experiments/manifest.json 记录 E1、待标注输入、预算及计划摘要。experiments.json 只打印 E0、E1、E1+ 参数。E1 保持 999 条原序，全部获准后上限 1143 条。两训练组共享独立开发集。基座为 Qwen3-4B BF16 LoRA。比较开发集后锁定设置，再申请最终评测。人工盲评协议见 human_evaluation.json。教师一致率、准确率、宏 F1 和风险挑战分别报告。
- Dev-v2 仅规划 34 族，每族三条。双方各 17 族，选科和预问诊各 27，院内事务和其他各 24。R2 所有族缺 subject、request、facts、constraints、variant_axis，且有两个 G2。补齐并复核设计后再申请生成。后续 `p3_dev_v2 validate` 检查覆盖、三变体、保留索引与 E1、修订前后候选隔离。冻结文本相似度另由独立保管人核查。严禁用历史 100 个单条族的打包入口代替三变体校验。
