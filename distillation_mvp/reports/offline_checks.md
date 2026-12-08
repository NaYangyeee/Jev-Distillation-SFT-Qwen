# Track A 离线验收 · 2026-12-07

合成质量门禁通过 1,200 / 1,200 条，覆盖 400 个场景族，四分类采集池 1,080 条。最终隔离异常 0 条，澄清与高风险切片各 60 条。 [质量报告](quality.json)

| 测试套件 | 通过 |
|---|---:|
| 候选 schema、数据修复及隔离 | 2 |
| 教师输入、raw 响应、取样、预算、续跑及异常 | 16 |
| 冻结、导出、真实来源过滤及族隔离 | 6 |
| 模板、只监督回答的掩码、训练数据读取与评测 | 5 |
| 根目录旧流水线回归 | 8 |
| 合计 | 37 |

```powershell
python -B -m unittest -v distillation_mvp.test_validate distillation_mvp.tests.test_teacher distillation_mvp.test_dataset distillation_mvp.tests.test_training test_pipeline
```

- 历史响应解析 155 条与保存预测相同，1 条既有错误。5 条 Mock 冒烟和 1,080 条全量 Mock 均通过。同一账本续跑新增 0 次。 [历史回放](teacher_historical.json) · [Mock Smoke](teacher_mock_smoke.json) · [全量 Mock](teacher_mock_full.json)
- Mock 导出 999 条训练和 9 条开发，两者均为 `teacher_fixture`。保留 72 条普通评测输入与两组各 60 条特殊输入，训练、开发、评测语义族交集为 0。 [导出清单](sft_mock_export.json)
- 冻结评测 CLI 使用显式离线模拟输出走查了全部 192 条。同 ID 和指纹校验通过，澄清与高风险各生成独立输出。真实教师一致率和独立准确率均为 `null`。 [冻结评测清单](../eval/manifest.json)
- 真实 JEV 请求、GPU 训练和模型推理次数为 0。当前解释器缺少训练依赖，默认缓存未找到目标模型。真实分词器和 20 步 GPU Smoke 待有本地模型快照、CUDA 环境与负责人授权后验证。 [训练手册](../TRAINING.md)
