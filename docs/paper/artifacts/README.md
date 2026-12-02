# 论文引用的运行产物

论文与进度报告里引用的每个数字，都能在本目录找到对应的机器可读产物。
`scripts/verify_paper_claims.py` 会逐条把文档里的数字与这些文件对照，不一致就报错退出。

| 文件 | 对应论文位置 | 内容 |
|---|---|---|
| `context_ablation_20261130T080734965303Z.summary.json` | Table I、Table II | 三视图消融的软件版本、数据与代码哈希、模型指纹、分区、指标 |
| `context_ablation_20261130T080734965303Z.view_trace.json` | §VI 误差分析 | 逐条：原始与变换后的输入指纹、预测、动作、动作理由 |
| `roleplay_20261126T071413207248Z.summary.json` | §III-B、§VI | 更早那次合成演练的基线，与本次运行复现同一模型指纹 |
| `offline_check_manifest_20261201.json` | §REPRODUCIBILITY | 离线检查与数据校验的逐项结果，环境版本，输入文件哈希 |

## 为什么复制而不是直接引用

`reports/local_runs/` 在 `.gitignore` 内（本地运行证据不进仓库）。
论文是公开材料，它的数字必须能被没有本地运行目录的读者核对，所以这里保留一份快照。

## 重跑方式

```powershell
cd 实验准备
python -B run_context_ablation.py     # 消融，写 reports/local_runs/context_ablation/<run_id>/
python -B run_roleplay.py              # 合成演练，写 reports/local_runs/roleplay/<run_id>/
python -B record_offline_checks.py     # 离线检查证据
```

脚本是确定性的：同样的输入、同样的种子应复现同样的模型指纹与指标。
`summary.json` 里的 `source_sha256` 记录了当时参与计算的每个源文件的哈希。
