# Qwen3-8B QLoRA 与冻结集评测

## 实验设置

| 实验 | 基础模型 | 数据计划 |
| --- | --- | --- |
| E0 | Qwen3-8B，冻结短提示词 | 直接推理 |
| E1 | 同一基础模型和提示词，加载 QLoRA | 约 1,000 条 JEV 弱标签 |
| E2 | 同 E1 | 约 4,000 条 JEV 弱标签 |
| E3 | 同 E1 | 约 8,000 条 JEV 弱标签 |

四组共用同一模型快照、冻结评测集、输入契约和贪心解码（greedy decoding）。推理统一以 NF4 加载基础权重。表中是首轮目标量级，以每次导出的实际训练和开发集计数为准。新增候选时沿用原冻结评测集及语义族排除规则。

训练仅监督助手标签及轮次结束标记（response-only masking），输入前缀与推理共用 Qwen3 的非思考聊天模板。开发集报告损失，冻结集报告分类指标。QLoRA 默认使用 4-bit NF4、BF16、秩 16、`q_proj`/`v_proj`、最大序列长度 1024 和固定随机种子。[Qwen3-8B 模型说明](https://huggingface.co/Qwen/Qwen3-8B)

## 本地校验与授权后训练

从仓库根目录运行。依赖包括与驱动匹配的 CUDA 版 PyTorch、PEFT、Datasets、Accelerate、bitsandbytes 和 `transformers>=4.51,<5`。此范围针对当前代码沿用的 Transformers 4.x 训练接口，实际版本组合以 GPU Smoke Test 核验后的 `run_manifest.json` 为准。

在 GPU 环境单独准备文本 Qwen3-8B 的本地快照，训练和评测命令按本地文件模式加载。下列 `$model` 可填快照路径。使用 Hugging Face 缓存中的仓库 ID 时，各次命令应附带同一个 `--revision` 提交哈希；准备或下载模型权重是独立操作。[Qwen3 支持版本](https://huggingface.co/Qwen/Qwen3-8B) · [Transformers Trainer 接口](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer)

```powershell
$model = 'Qwen/Qwen3-8B'
$root = 'distillation_mvp'
$runs = "$root/runs"
$e1Data = "$root/data/E1"
$smoke = "$runs/E1/smoke20"
python -m unittest -v distillation_mvp.tests.test_training
python train_qlora.py --model $model --local-files-only --validate-only --train "$e1Data/train.jsonl" --dev "$e1Data/dev.jsonl"
```

第二条命令可以改用离线采集导出的 `teacher_fixture` 文件，使用真实分词器检查前缀边界、标签结束标记和序列长度。GPU 路径要求 `teacher_pseudo` 与 `jev_live` 来源。当前工作站的基础 Python 缺少训练依赖和默认路径下的 Qwen3-8B 缓存，已运行的离线单测使用分词器替身。

GPU Smoke Test 在合格 E1 导出和负责人授权后执行。使用一张支持 BF16 的 CUDA GPU，运行 20 个优化器步，每步梯度累积 2，最后一步检查开发集损失。申请的试运行资源上限为 0.5 GPU 小时，由运行环境设 30 分钟作业时限。以 `trainer_state.json` 中 `global_step=20`、有限的训练及开发集损失、最终适配器和 `run_manifest.json` 验收，再根据实测速率申请正式训练和推理预算。

```powershell
python train_qlora.py --model $model --local-files-only --train "$e1Data/train.jsonl" --dev "$e1Data/dev.jsonl" --output $smoke --max-steps 20 --eval-steps 20 --gradient-accumulation 2
```

正式训练使用已经过真实教师标注的相应数据目录。E1 使用仓库中已核验的 999 条训练数据。E2、E3 分别在扩量与授权完成后按同一命令替换 `$experiment` 执行。

```powershell
$experiment = 'E1'
$dataset = if ($experiment -eq 'E1') { $e1Data } else { "$runs/$experiment/data" }
$adapter = "$runs/$experiment/adapter"
python train_qlora.py --model $model --local-files-only --train "$dataset/train.jsonl" --dev "$dataset/dev.jsonl" --output $adapter --epochs 2 --gradient-accumulation 32
```

## 模型评测

四组共用仓库中的 72 条 JEV 教师参考和同一冻结评测集。参考文件只保留评测所需的分类选项和绑定字段。E0 先运行基础模型。E1、E2、E3 各自在适配器就绪后执行第二条命令。

```powershell
$evalInput = "$root/eval/eval.jsonl"
$evalManifest = "$root/eval/manifest.json"
$ledger = "$root/data/E1/teacher_eval_reference.jsonl"
python -m distillation_mvp.evaluate --experiment E0 --model $model --input $evalInput --manifest $evalManifest --teacher-ledger $ledger --output-dir "$runs/E0/eval"
python -m distillation_mvp.evaluate --experiment $experiment --model $model --adapter $adapter --input $evalInput --manifest $evalManifest --teacher-ledger $ledger --output-dir "$runs/$experiment/eval"
```

教师一致率（Teacher Agreement）使用同 ID、同输入指纹、同政策版本的格式合格 JEV 实际预测。独立准确率（independent accuracy）使用经独立复核的正式参考标签，通过 `--independent-gold PATH` 传入。该 JSONL 每行包含 `id`、`policy_version`、`input_fingerprint`、`label`、`label_state=human_approved`、`source=independent_human_gold`、`review_batch_id`。同一个独立参考快照应用于所有实验。当前缺少独立参考时，独立准确率显示 `null`，并保留可评样本数和匹配分母。

澄清与高风险切片各写入独立预测文件，报告输出分布用于诊断。普通四分类分母只使用 `teacher_agreement` 范围的样本。可加 `--predictions <已有预测 JSONL>` 对同一冻结文件离线重算报告。预测 JSONL 字段为 `id`、`input_fingerprint`、`raw_output`，报告记录预测来源和相关文件校验和。
