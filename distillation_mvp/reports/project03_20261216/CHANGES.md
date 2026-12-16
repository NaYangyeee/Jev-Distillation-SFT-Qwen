# 待提交范围与复现清单

按远端 fba0e47 和本地 b1aa8c9 对照。以下 57 个路径均已用干净副本实测。详见 [逐文件 SHA-256](release.json)。保留原数据提交，工程、交接与报告分开审阅。验收完成后，项目负责人已另行授权本次推送。

请核对 b1aa8c9 额外携带的构建脚本和供应方报告。它们未纳入重放覆盖包，供应方对全部重写的说明与 20 条原始指纹冲突。

## 已有本地数据提交中需要的文件，勿重复提交（11）

- `distillation_mvp/reports/project03_20261215/dev_v2_scenario_matrix_r2.json`
- `distillation_mvp/tasks/generation-v1/revisions/claude-v2/changes.jsonl`
- `distillation_mvp/tasks/generation-v1/revisions/claude-v2/diff.md`
- `distillation_mvp/tasks/generation-v1/revisions/claude-v2/handoff_to_codex.md`
- `distillation_mvp/tasks/generation-v1/revisions/claude-v2/manifest.json`
- `distillation_mvp/tasks/generation-v1/revisions/claude-v2/provenance.json`
- `distillation_mvp/tasks/generation-v1/revisions/claude-v2/review_queue.jsonl`
- `distillation_mvp/tasks/generation-v1/revisions/claude-v2/revision_log.jsonl`
- `distillation_mvp/tasks/generation-v1/revisions/claude-v2/sha256.json`
- `distillation_mvp/tasks/generation-v1/revisions/claude-v2/train-v1.jsonl`
- `scripts/__init__.py`

## 工作区已有文件的修改，按差异审阅（11）

- `distillation_mvp/compare_runs.py`
- `distillation_mvp/evaluate.py`
- `distillation_mvp/model_loading.py`
- `distillation_mvp/teacher.py`
- `distillation_mvp/tests/test_compare_runs.py`
- `distillation_mvp/tests/test_training.py`
- `distillation_mvp/validate.py`
- `scripts/audit_data_quality.py`
- `scripts/build_gpt_blind_review_sheet.py`
- `scripts/check_claude_tranche1.py`
- `train_qlora.py`

## 工作区新增工程文件（35）

- `distillation_mvp/configs/claude_r1_receipt.json`
- `distillation_mvp/configs/claude_r1_review.jsonl`
- `distillation_mvp/configs/p3_exclusions.json`
- `distillation_mvp/configs/p3_family_screen.json`
- `distillation_mvp/configs/project03_4b.json`
- `distillation_mvp/p3_audit.py`
- `distillation_mvp/p3_blind.py`
- `distillation_mvp/p3_consensus.py`
- `distillation_mvp/p3_dataset.py`
- `distillation_mvp/p3_dev_v2.py`
- `distillation_mvp/p3_experiments.py`
- `distillation_mvp/p3_guard.py`
- `distillation_mvp/p3_intake.py`
- `distillation_mvp/p3_jev.py`
- `distillation_mvp/p3_offline.py`
- `distillation_mvp/p3_packets.py`
- `distillation_mvp/p3_providers.py`
- `distillation_mvp/p3_revision.py`
- `distillation_mvp/project03.py`
- `distillation_mvp/tasks/README.md`
- `distillation_mvp/tasks/generation-v1/claude.jsonl`
- `distillation_mvp/tasks/generation-v1/gpt.jsonl`
- `distillation_mvp/tasks/generation-v1/policy.json`
- `distillation_mvp/tests/test_p3_blind.py`
- `distillation_mvp/tests/test_p3_blind_issue.py`
- `distillation_mvp/tests/test_p3_dataset.py`
- `distillation_mvp/tests/test_p3_dev_v2.py`
- `distillation_mvp/tests/test_p3_experiments.py`
- `distillation_mvp/tests/test_p3_intake.py`
- `distillation_mvp/tests/test_p3_jev.py`
- `distillation_mvp/tests/test_p3_providers.py`
- `distillation_mvp/tests/test_p3_revision.py`
- `distillation_mvp/tests/test_project03.py`
- `docs/PROJECT03_JOINT.md`
- `scripts/verify_project03_release.py`

## 交接与验收证据

- `docs/AGENT_HANDOFF.md` 和 `docs/paper/任务分工表_下一轮.md` 仅审阅本轮新增段落。
- `distillation_mvp/reports/project03_20261216/` 的报告、测试摘要、失败清单、实验计划与证据索引。
- 不提交 `runs/`、私有映射、答案、账本、临时副本、二进制覆盖包或环境文件。其他既有工作区修改另审。
