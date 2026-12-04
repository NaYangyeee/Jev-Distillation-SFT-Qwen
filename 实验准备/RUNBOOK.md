# 可执行命令手册

下面的正式实验命令用于数据/模型就绪之后；本轮只运行了准备和软件检查。所有路径相对本“实验准备”目录。不要把示例中的占位路径当作已有文件。

## 合成数据全流程演练

先按根目录 README 安装准备依赖，再从本目录运行 `python -B run_roleplay.py`。脚本固定读取 `roleplay/scenarios.json`，依次执行模拟临床流程复核、双角色标注、分歧仲裁、分区校验、CPU TF-IDF 基线拟合、开发集校准和阈值选择、留出样本路由及验收。

脚本输出本次报告路径 `../reports/local_runs/roleplay/<run_id>/summary.json`。两份投票来自脚本。模拟接管信号单独注入，升级样本继续待专业复核。为验证现有接口，合并后带有审批字段的测试记录只写入临时目录，退出时清理。报告保留逐条证据、仲裁理由、预测与动作。正式标注包和研究结果文件继续用于正式工作。

## 数据台账与教师参考审计（2026-12-01 新增）

三项命令，全部离线：不调用教师、不训练、不联网。

```powershell
cd 实验准备
python -B build_candidate_ledger.py      # 来源与语义族台账、训练侧候选池、重复复核队列
python -B audit_teacher_references.py     # 历史教师参考的形状与分歧审计
python -B record_offline_checks.py --run-id 20261201T090000Z --label nayang-prep
```

- `build_candidate_ledger.py` 产出 `reports/candidate_ledger.v1.json`（逐条来源、教师参考、族归属、标注状态）、
  `reports/candidate_ledger.v1.md`（人读摘要）、`reports/duplicate_review_queue.v1.jsonl`（待人工复核的近重复与
  分区冻结阻塞项）、`data/train_candidate_pool.v1.jsonl`（156 条 `partition=train_unlabeled` 候选池）。
  **它不写 `semantic_cluster_id`**：按协议该字段必须由人确认后才能填。
- `audit_teacher_references.py` 产出 `reports/teacher_reference_audit.v1.json` / `.md`。
  它描述历史响应的形状与教师之间的一致性，**不是教师准确率**。
- `record_offline_checks.py` 跑两套离线检查与数据校验，把证据写进新的 run id 目录，不覆盖历史报告。

## 首轮标注与负责人决策（2026-12-02 新增）

决策是**数据**，脚本只负责应用。这样任何一条判断都能单独复核或推翻，不用重跑全流程。

```powershell
cd 实验准备
python -B build_first_pass_decisions.py   # 生成逐条决策表 decisions/first_pass_nayang.v1.json
python -B apply_first_pass.py              # 把决策写进 data/annotation_nayang.v1.jsonl
python -B build_new_scenarios_nayang.py    # 生成 22 条新场景（4/4/4/10 配比）
```

- `decisions/semantic_clusters.v1.json` 是语义簇确认结果，由 `build_candidate_ledger.py` 读取并写进候选池。
- `apply_first_pass.py` 只填 `annotation` 与 `comment`，不碰 `record_id`/`policy_version`/`inputs`/`input_hash`；
  输入与 canonical 不一致时直接报错退出。写完会逐条跑 `validate_record`。
- `review_status` 一律保持 `pending`，由合并脚本记录，不由标注者改。
- 首轮标注的出处是 `agent-as-nayang-primary-2026-12-02`，**不是独立人类标注者**。

第二位标注者交回后合并：

```powershell
$mergeRun = 'merge-' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ')
$realAnnotator = Read-Host '第二位人类标注者的可追溯代号'
python -B merge_annotations.py `
  --left data/annotation_you.v1.jsonl `
  --right data/annotation_nayang.v1.jsonl `
  --output "../reports/local_runs/$mergeRun/mixed_annotation_diagnostic" `
  --left-name "$realAnnotator" `
  --left-source human `
  --right-name agent-as-nayang-primary-2026-12-02 `
  --right-source agent `
  --partial-diagnostic
```

只有已核对来源回执的人类票据才应声明 `--left-source human` 或 `--right-source human`。来源未确认时用默认 `unknown`，如实记录代号。部分诊断将缺件、输入或指纹漂移、无效证据、署名冲突单条留在 `unresolved.jsonl`，并保留可信单侧票。`human_approved.jsonl` 为空，诊断计数与正式一致性分开。重复或未知 ID 仍视为整包错误。每次使用新目录，以 `agreement.json` 作为输出完成标记。

## 论文与进度文档

`docs/paper/*.md` 是唯一真源。重新生成 Word 版本：

```powershell
python -B scripts/build_paper_docs.py --memo 数据核验与候选台账_20261201.md --memo 进度报告_20261201.md --memo 任务分工表_下一轮.md
```

需要 `python-docx`（装在 `.venv/prep-deps`，不在 `requirements-prep.txt` 内）。
生成的 `.docx` 会被工作区透明加密，Word 可正常打开；同目录的 `.docx.bin` 是原文副本，
`manifest.json` 记录 SHA-256。自检渲染（可选，需要 `aspose-words`）：
`python -B scripts/render_paper_docs.py`。详见 `docs/ENVIRONMENT_NOTES.md`。

## 本轮已可运行

```powershell
Set-Location 'C:\Users\Administrator\hgdoctor-intent-lab\实验准备'
$carePython='C:\Users\Administrator\miniconda3\python.exe'
& $carePython .\prepare.py validate --input data/candidates.canonical.jsonl --output reports/data_validation.json
& $carePython -m unittest -v test_preparation.py
```

仅两侧已通过独立人类来源、证据校验和必要审批时，执行正式合并。源码允许用署名参数记录两侧的实际标注者：

```powershell
$mergeRun = 'merge-' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ')
$leftAnnotator = Read-Host '左侧真人标注者的可追溯代号'
$rightAnnotator = Read-Host '右侧真人标注者的可追溯代号'
& $carePython .\merge_annotations.py --left data/annotation_you.v1.jsonl --right data/annotation_nayang.v1.jsonl --output "../reports/local_runs/$mergeRun/dual_human_merge" --left-name "$leftAnnotator" --right-name "$rightAnnotator" --left-source human --right-source human
```

空白包会得到0条通过。分歧/安全升级继续未决；不要直接把pending批量改成human_approved。若输入需要修改，开新版本、重标；不能沿用旧hash的预测。

## 分割与冻结

先填写真实patient/session/family/site/time分组并按协议分区，再运行validate。外院必须真实hospital_real且有site_id，时间外测须有真实事件时间。合成数据不能伪装外院或未来样本。对近重复报告人工复核后填semantic_cluster_id；当前字符TF-IDF只是上下文近邻筛查，不是完整句向量语义审计。

冻结时保存：数据与分割hash、标注指南版本、教师prompt/版本、模型revision与adapter hash、推理模板、随机种子、训练配置、费用账本。源码和数据冻结后再开正式测试。当前来源文件hash已保存在sources/manifest.json。

## 学生预测文件契约

每条预测至少包含record_id、input_hash、prediction、完整probabilities、format_valid和model_run_id。model_run_id绑定真实checkpoint/adapter版本，不能只填容易漂移的服务别名。

```json
{"record_id":"实际ID","input_hash":"对应inputs的SHA256","prediction":"triage","probabilities":{"triage":0.7,"preconsult":0.1,"info":0.1,"other":0.1},"format_valid":true,"model_run_id":"实际权重和adapter指纹","action":null}
```

这些概率只能来自真实可说明的四类评分接口；不要让生成模型随口写0.99。没有完整概率时可以跑硬标签分类指标，不能拟合温度、做风险—覆盖率或伪造class-KL。

## 未来CPU基线入口

```powershell
& $carePython .\baseline_tfidf.py --train YOUR_APPROVED_TRAIN_GOLD.jsonl --evaluate YOUR_DEV_CALIBRATION.jsonl --output reports/tfidf_dev_calibration.jsonl
```

这是实际训练命令，本轮没有执行。重复seed在固定完整数据上可能得到确定性结果，不能把它当作五次独立随机训练。

先使用相同train/settings给dev_calibration、dev_policy和每个测试集各生成预测。预测内容/分组不能与训练泄漏。8B和中文encoder也应输出同一契约，便于共用评测。

## 校准 → 选阈值 → 冻结 → 评分

```powershell
& $carePython .\prepare.py calibrate --gold YOUR_DEV_CALIBRATION.jsonl --predictions reports/MODEL_dev_calibration.jsonl --output reports/MODEL_temperature.json
& $carePython .\prepare.py fit-policy --gold YOUR_DEV_POLICY.jsonl --predictions reports/MODEL_dev_policy.jsonl --calibration reports/MODEL_temperature.json --output reports/MODEL_policy.json
& $carePython .\prepare.py apply-policy --input YOUR_FROZEN_TEST.jsonl --predictions reports/MODEL_test_raw.jsonl --calibration reports/MODEL_temperature.json --policy reports/MODEL_policy.json --output reports/MODEL_test_policy.jsonl
& $carePython .\prepare.py evaluate --gold YOUR_FROZEN_TEST.jsonl --predictions reports/MODEL_test_policy.jsonl --output reports/MODEL_test_metrics.json
```

每个seed/checkpoint分别校准，不能跨权重套温度。阈值搜索中的成本权重是研究候选，尚未取得临床部署批准。独立安全标记来自实际审核的规则/模块，不得用测试金标risk_trigger作为推理输入；未配置时报告缺失，不能宣称已有临床安全层。

## 主动标注与随机对照

```powershell
& $carePython .\prepare.py select --pool YOUR_TRAIN_UNLABELED.jsonl --predictions YOUR_STUDENT_POOL_PREDICTIONS.jsonl --method hybrid --budget 250 --output plans/active250.jsonl
& $carePython .\prepare.py select --pool YOUR_TRAIN_UNLABELED.jsonl --method random --budget 250 --output plans/random250.jsonl
```

两者只能读同一训练池，均按真实判断票数和人工预算算成本。方法使用上下文字符多样性、学生margin和教师分歧；没有冒充论文中更复杂的句向量/风险模型，也没有执行token级OPD。

## 五seed统计与Holm

```powershell
& $carePython .\prepare.py compare --gold YOUR_FROZEN_TEST.jsonl --left A_seed11.jsonl A_seed23.jsonl A_seed42.jsonl A_seed67.jsonl A_seed101.jsonl --right B_seed11.jsonl B_seed23.jsonl B_seed42.jsonl B_seed67.jsonl B_seed101.jsonl --seeds 11 23 42 67 101 --replicates 10000 --output reports/A_vs_B.json
& $carePython .\prepare.py holm --pvalues YOUR_PREREGISTERED_CONTRAST_PVALUES.json --output reports/holm.json
```

左右同位置必须是同seed和同测试输入；不能挑表现最佳的checkpoint/seed后再改对比。Holm输入对应协议中主要比较族，不能在看到p值后把不喜欢的对比删掉。

## 结果登记

每个run填写plans/results_registry.template.json的副本：数据版本、训练预算、有效样本数、model_run_id、逐seed指标、失败状态、解析/截断率、费用、预测文件hash和耗时环境。没有跑过的值保持null，不能填候选标签一致率代替金标指标。
