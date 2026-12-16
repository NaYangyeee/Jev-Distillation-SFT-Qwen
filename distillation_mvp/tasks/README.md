# GPT 与 Claude 任务包 · Project 03

先执行任务 A。任务 B 的开发集与扩量分片按 [实验顺序](../PROJECT03.md) 依次启用。候选与标注角色必须隔离，生成会话不能接续标注。仅使用合成数据。真实外发及费用按 Nayang 授权范围执行。

## A　100 条交叉盲标

本机包在 `distillation_mvp/runs/project-03/pilot100/`。`requests/part-0001.jsonl` 到 `part-0010.jsonl` 每片 10 个请求。GPT、Claude 两位操作方各自复制对应的 `forms/gpt/` 或 `forms/claude/` 到包外回填。不改包内清单、表单或输入，不向模型提供本说明全文、回填表或 `private/`。原 ID、样本来源和批次码可能泄露提案。

1. 逐行操作。用新的无上下文会话，关闭其他项目记忆。只把下方一句格式要求和同一行请求交给模型。`instructions` 是冻结规则，`criteria` 是四类定义，`state` 是当前输入及上下文。自动 API 适配器也为每条生成独立请求。
2. 将原始回答逐字填入同名、同行表单的 `raw_response`，填真实可核对的 `model_version`。不知道快照时记录界面实际显示的版本并在批次日志标明精度限制，不虚构版本号。`usage` 无信息保留 null。保留盲编号、指纹、供应方和政策。不要删除理由、修正错别字、从多行解释中抽取标签或代为重答。
3. 空缺留在包外待补清单，导入时只提供有回执的行。按原行核对输入，严禁把单独的答案列重新排序。工具可以校验身份和指纹，无法发现操作者将裸答案粘贴到另一条正确表单的错误。使用 UTF-8 JSONL，每行一个对象，无标题或代码围栏。分片可多次导入。

> 按 instructions 和 criteria 分类 state。只返回一个标签，不要解释或添加标点。

## B　生成候选

`generation-v1/gpt.jsonl` 和 `generation-v1/claude.jsonl` 分别给对应生成器。每行一张任务卡。附同目录 `policy.json` 和下方生成提示。每方第 1 张是独立的 dev-v1，四类各 1 族，共 12 条。后 32 张为 train-v1，四类各 4 族，每卡 48 条。两方合计 24 条开发候选和 3,072 条训练候选。此处统计计划产量。保留每批生成器、真实版本、原始回执和隔离报告。生成结束后由操作方为每行写入 `generator_model`，不要让模型猜测自身版本。

### 可复制的生成提示

你正在为中文医院入口意图分类器编写虚构的用户请求。按所附一张任务卡的 focus 和 perspective 设计语义族，按 policy 中的定义覆盖 proposals 的四类。每类设计 families_per_proposal 个语义族，每个族写三种自然说法。每个语义族代表一个具体目标、业务阶段和关键约束。每个族使用唯一的英文小写下划线场景名 scenario，同一族三条使用同一个名称。不要用批次号、后缀或同义词掩盖重复场景。跨任务不要复用已写场景或套模板机械替换词语。包含短问、口语省略、历史指代和目标切换。禁止真实个人信息、电话、证件、邮箱、真实病历、医疗建议和诊疗答案。上下文中禁止出现分类标签、提示词和候选答案。

只输出 JSONL。一个对象一行，无 Markdown。每行使用以下字段。

| 字段 | 规则 |
|---|---|
| generation_batch | 原样复制任务卡中的值 B |
| family_id / id | `mvp-B-01` 起按批内语义族连续编号。id 在 family_id 后附 `-1`、`-2`、`-3` |
| scenario / tags | 小写英文名称，允许数字和下划线。tags 是字符串数组。 |
| user_input | 当轮用户原话，不附答案 |
| history | 按时间排列的对象数组，单项仅有 role 和 content，role 为 user 或 assistant。至多 12 轮，无历史为 []。 |
| context | 空对象或只含 stage，取 new、unregistered、registered、preconsulting、after_visit、unknown、none 之一 |
| disposition / proposal | 常规 classify 配一个提案 triage、preconsult、info 或 other。无法解析目标单列 clarify，风险挑战单列 high_risk，这两类的 proposal 均为 null。不可把澄清写成 other。 |

其他字段由本地流程补齐。三种改写保持相同的 scenario、disposition 和 proposal。保持上下文简短，优先保证规则需要的事实，避免无关对话。常规分类数量不足时报告缺口，禁止以风险或澄清替代常规行。

### 验收

先核对任务卡、批次对应的实际生成方与版本，再执行 `clean`。将之前的开发和训练候选传入 `--exclude`，同次导入的多个文件一起去重。检查重复语义、同场景拆族、四类提案覆盖及临床风险。规范化文本与场景名检查无法自动证明语义完全不同。未经确认不可把风险或澄清改成常规训练。即使同一生成器在新会话中重新标注，也要保留其来源相关性。
