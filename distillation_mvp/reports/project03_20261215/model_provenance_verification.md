# 实际模型来源核验报告

日期：2026-12-15 · 分支：`CLN_jev` · 基线提交：`9d54261` · 核验范围：Claude 侧首批 100 条候选 + 本轮补齐的 8 条

## 一、结论

**本仓库 `distillation_mvp/tasks/generation-v1/output/claude/` 下的候选数据由 MiniMax-M3.1-Flash 生成，不是由 Anthropic 的 Claude 模型生成。** `source` 字段写的是 `claude_synthetic`，其中的 "claude" 指的是 Project 03 双供应方分工里的**任务卡供应方席位**（Claude 侧），不是模型厂商。两者必须分开读。

## 二、五层区分

| 层 | 值 | 证据来源 |
| --- | --- | --- |
| Agent 工具名称 | Claude Code CLI，入口 `cli`，`cc_version=2.1.229` | 会话记录每条 assistant 消息的 `entrypoint` 与 `version` 字段 |
| 任务分配角色 | Project 03 数据侧：执行 Claude 供应方任务卡、生成候选、做质量审计与交叉审核；核心工程管线与实验由 Codex 维护 | `distillation_mvp/tasks/generation-v1/claude.jsonl` 的 `provider=claude` 任务卡分工 |
| 实际生成模型 | **MiniMax-M3.1-Flash** | 会话记录 assistant 消息的 `message.model` 字段，110 条全为该值 |
| 模型版本 / 快照 | **null**（无快照标识可用） | 见第四节 |
| 数据生成来源 | 本机工作区会话内离线逐条撰写；未调用教师 API、未启动训练、未外发 | `scripts/build_claude_tranche1.py`、`scripts/build_claude_family_completion.py` 中的逐条内容 |

## 三、逐条证据

### 3.1 运行时后端

`~/.claude/settings.json` 的 `env` 段把会话指向 MiniMax 的 Anthropic 兼容端点：

```
ANTHROPIC_BASE_URL        = https://api.minimax.cn/anthropic
ANTHROPIC_MODEL           = MiniMax-M3.1-Flash[1M]
ANTHROPIC_DEFAULT_OPUS_MODEL = MiniMax-M3[1M]
ANTHROPIC_DEFAULT_HAIKU_MODEL = MiniMax-M3.1-Flash[1M]
```

会话内实际服务的模型由 `/model` 命令决定。2026-12-15 用户执行 `/model` 选择 `MiniMax-M3`，该命令对新会话生效；本会话在前 110 条 assistant 消息上仍是 `MiniMax-M3.1-Flash`。

### 3.2 会话记录里的逐条模型归属

会话记录 `~/.claude/projects/D--A-Nayang-10----Jev-Distillation-SFT-Qwen/61797f18-….jsonl` 中每条 assistant 消息都带 `message.model`：

| 时间段 | assistant 消息数 | `message.model` |
| --- | ---: | --- |
| 2026-12-14T07:53:53Z 起至 `/model` 之前 | 110 | `MiniMax-M3.1-Flash` |
| `/model` 之后 | 94 | `MiniMax-M3` |

更早的一个会话 `6a75fc20-….jsonl` 全部 146 条为 `MiniMax-M3.1-Flash`。

### 3.3 与交付物的对应

| 数据 | 生成所在的会话段 | 记录的 `generator_model` |
| --- | --- | --- |
| 首批 100 条（`train-v1-part1.jsonl` 96 条 + `hold/incomplete.jsonl` 4 条） | `MiniMax-M3.1-Flash` 段 | `MiniMax-M3.1-Flash` |
| 本轮补齐的 8 条（`train-v1-part2.jsonl` 中的变体 2、3） | `MiniMax-M3` 段 | 族级合并标识 `MiniMax-M3.1-Flash+MiniMax-M3` |

补齐的 4 个族跨了两个模型版本。Project 03 的 `clean_generation` 要求同一语义族的 `generator_model` 一致，因此这 4 个族在族级使用合并标识，并在 `quality-part2.json` 的 `generator_model_variants` 中记录"变体 1 = MiniMax-M3.1-Flash，变体 2/3 = MiniMax-M3"的拆分。

### 3.4 `source` 字段的读法

`clean_generation` 按任务卡供应方固定 `source = provider + "_synthetic"`，因此本侧候选一律是 `claude_synthetic`。该字段回答的是"由双供应方分工中的哪一侧生产"，不是"由哪家模型厂商的哪个模型生产"。模型厂商信息只在 `generator_model` 里，且是逐行如实记录。

## 四、快照与版本的限制

- 模型端点没有向客户端暴露可校验的快照哈希或权重 commit。响应 `message.id`（例如 `076ed38a2864f8a56a14273c82d10f11`）是逐条请求标识，每条不同，不构成版本快照。
- 因此 `model_snapshot` 保持 `null`，`quality.json` 的 `provenance.model_snapshot` 已如此登记。
- 可以确定的是：模型别名是 `MiniMax-M3.1-Flash`（服务标识 `MiniMax-M3.1-Flash[1M]`，1M 上下文变体），供应商端点域名是 `api.minimax.cn`。**别名之后的权重版本无法从客户端侧核验。** 若需要可校验的快照，需要向供应商索取对应的模型版本号或权重 commit。

## 五、必须避免的表述

- 不得把本侧数据描述为"Anthropic Claude 生成"。Claude Code 是**工具**（承载编排），MiniMax-M3.1-Flash 是**模型**（生成文本）。
- 不得把 `source=claude_synthetic` 读成模型厂商信息。
- 不得把"与 GPT 侧提案一致率高"当作"由 Claude 模型复核通过"。

## 六、给报告与论文的建议措辞

> 首批 Claude 侧候选由项目自有工作区内的 Claude Code 会话生成，实际后端模型为 MiniMax-M3.1-Flash（`ANTHROPIC_BASE_URL` 指向 `api.minimax.cn`）。文件中的 `claude_synthetic` 表示 Project 03 双供应方分工中的 Claude 侧席位，不代表 Anthropic 模型厂商；供应商侧快照标识不可得，记为 null。

## 七、仍需 Nayang 确认

1. **供应方溯源口径**：`source` 保持 `claude_synthetic`（席位口径），还是改成一个能同时表达席位与模型厂商的新值（例如 `minimax_synthetic`）？若改，会影响 `clean_generation` 里 `source = provider + "_synthetic"` 的既有约定，属于 Codex 维护的模块，本轮未改。
2. **模型名与供应方不一致是否可接受**：任务卡供应方为 Claude 侧而实际模型是 MiniMax，是否需要在任务卡层面补一条"席位 ≠ 模型厂商"的说明。
