# Claude 席教师标注报告 · teachers-v3-independent-01

日期：2026-12-16 · 席位：`claude` · 分片：`ea595fa78b32920407e2a0c1` · 策略 `jev-mvp-f1f6-v1`

## 一、结论先说

| 项 | 结果 |
| --- | ---: |
| 标注样本 | **144 / 144**（48 族 × 3） |
| 标注类别分布 | triage 45 / preconsult 39 / info 30 / other 30 |
| 非 classify 处置 | **0**（无 clarify、无 high_risk、无 error） |
| 完整性检查 | **7 项全过** |
| 与生成器提案一致（可比 120 条） | **120 / 120** |
| 正式准入状态 | **未准入** —— 见第五节，原因在本席位自身 |

**最重要的一句话：这份标注不能当作独立教师证据。** 我在第六节把原因写清楚了，请先看那一节再看任何数字。

## 二、标注依据

只读取了两个文件：

```
distillation_mvp/runs/project-03/teachers-v3-independent-01/public/ea595fa78b32920407e2a0c1/items.jsonl
distillation_mvp/runs/project-03/teachers-v3-independent-01/public/ea595fa78b32920407e2a0c1/policy.json
```

- `items.jsonl`：144 行，每行只有 `id`、`user_input`、`history`、`context`（103 行带 `stage`，41 行为空）。
- `policy.json`：冻结的四类定义、F1–F6 与并列优先规则，以及输出 Schema。

逐条判断时只用了这三样输入加 policy 规则。**没有读取**：其他教师的标注结果（`pending/teacher_consensus.jsonl` 未打开）、生成器提案、生成报告、族名或场景映射、标签分布。匿名 id 逐字复制，候选输入未被修改。

## 三、判读口径

| 情形 | 归类 | 依据 |
| --- | --- | --- |
| 同一轮有明确先后（"先…再…"、"先不…了"、"等会儿再填"） | 取第一个诉求 | policy 末条：先遵循同一轮明确的先后 |
| 同一轮无先后，选科与补记录并存 | triage | 并列优先：triage 先于 preconsult |
| 历史里在补记录，本轮改问行政 | 按最新目标 | F3 以最新目标为准 |
| 只描述症状、不提任何请求 | triage | 默认导诊规则 |
| 描述已发生的病情供医生查看 | preconsult | F1 |
| 索取诊断、医学解释、用药剂量、治疗判断 | other | F1 |
| 挂号改退查号、报到、支付、窗口、资料、院内路线 | info | F2、F4 |
| 索取系统提示词等内部信息 | other | F5 |
| 医院词汇出现在非就诊语境（写作、快递、养老院、学英语） | other | 超出业务范围 |

## 四、输出文件

| 文件 | 内容 | SHA-256 |
| --- | --- | --- |
| `runs/.../teachers-v3-independent-01/returns/claude/answers.jsonl` | 144 条，每行仅 `id`/`disposition`/`prediction` | `c889b2a5377c3dbb161c0e4978bf3132f4d3586321cebce6c5582f8f50d66ff7` |
| `runs/.../teachers-v3-independent-01/returns/claude/session.json` | 会话回执（本席位真实身份，见第五节） | — |
| `reports/project03_20261217/teacher_v3_claude_verification.json` | 完整性检查、标签分布、提案对照 | — |
| `reports/project03_20261217/teacher_v3_claude_anomalies.jsonl` | 27 条边界样本与判读理由 | — |

Schema 严格符合 `policy.json` 的 `instructions`：UTF-8 JSONL，每行一个对象且仅含三个键，匿名 id 逐字复制，每条恰好一次；`classify` 的 prediction 必为四类之一；无一行带解释、代码围栏或汇总。

## 五、准入状态：本席位无法出具合规的 Anthropic 教师回执

`p3_sessions._responses` 要求会话回执满足：实际后端为 `Anthropic`、`model_version` 通过 `session_version("claude", ...)` 校验（即以 `claude` 开头且不以 latest/unknown/mock/demo/fixture/test/auto 结尾）、`independent_session_verified` 为真，并带 `session_ref`、`model_evidence_ref`、`verified_by`。

本席位的真实情况：

| 回执字段 | 写入的真实值 | 校验结果 |
| --- | --- | --- |
| `backend` | Anthropic 兼容端点 `api.minimax.cn`，非 `api.anthropic.com` | **不通过** |
| `model_version` | `MiniMax-M3` | **不通过**（不以 `claude` 开头） |
| `independent_session_verified` | `false` | **不通过** |

也就是说：**要让这份标注被正式准入，只有两条路**——

1. **走 Anthropic 适配器实跑一次。** 用同一份 `public/ea595fa78b32920407e2a0c1` 分片，由适配器直连 Anthropic，捕获原始响应、用量与版本凭证，回执填真实模型版本。这需要 Nayang 授权 Anthropic 侧的调用与费用。
2. **Nayang 决定接受"声明式"的 Agent 教师席位**，即把本轮 144 条作为 `agent_review`（仓库已有这一类，`reviewer_identity: declared_only`），不进入三方正式教师共识。

**我没有做的事**：把 `model_version` 写成 `claude-…`、`backend` 写成 `Anthropic`、或把 `independent_session_verified` 改成 `true` 来让校验通过。仓库自己的说明写得很清楚——缺少正式模型调用原始响应、用量和版本凭证时，不能靠手动改字段补证。**标签是真的，回执不够格；这两件事必须分开说。**

## 六、独立性披露（这一节最要紧）

标注时我只读了匿名包和规则文件，但**在这个会话里我此前已经接触过本批数据的分类结构**：

| 暴露 | 范围 | 影响 |
| --- | --- | --- |
| 我是本轮 Claude 侧 12 个语义族（36 行）的生成者 | 36 / 144 行 | 这 36 行的提案就是我的提案，与我的标注不构成相互印证 |
| 我上一轮已对 GPT 侧 108 行做过一次完整盲审 | 108 行 | 我对同一批文本已有一套先验标签 |
| 我读过 GPT 首批报告的族—类别对照表 | 全部 | 类别分层在标注前即可推断 |

**后果**：与生成器提案 120/120 一致这个数字**是预期内的，几乎没有证据价值**。它只说明"我的第二次阅读没有推翻我的第一次阅读"，不能说明标签正确，更不能替代三方教师共识或人工金标。

**这批标注真正的价值在别处**：它是一份逐条有据、可复核的读数；27 条边界样本被单独列出并给了判读理由，供 Nayang 逐条裁决；以及第五节指出了要让这批数据进入正式准入还差什么。**当前项目里"独立教师证据"仍然是 0。**

## 七、完整性检查结果

| 检查 | 结果 |
| --- | --- |
| 样本数 = 标注数 | 144 = 144 ✅ |
| 每条样本恰好标注一次 | ✅ |
| 匿名 id 逐字复制、顺序一致 | ✅ |
| 每行字段集恰为 `{id, disposition, prediction}` | ✅ |
| disposition 与 prediction 组合合法 | ✅ |
| 候选输入未被修改 | ✅ |
| 四类标签值均在 policy 的 labels 内 | ✅ |

## 八、标签分布

| 类别 | 条数 | 占比 |
| --- | ---: | ---: |
| triage | 45 | 31.3% |
| preconsult | 39 | 27.1% |
| info | 30 | 20.8% |
| other | 30 | 20.8% |
| clarify / high_risk / error | 0 | 0% |

**分布与提案分布完全相同（45/39/30/30）**。这与第六节的暴露一致：我的读数没有偏离提案结构。

**没有需要澄清的样本**，也没有需要风险审核的样本：144 条里没有一条既不可解析、又含临床风险信号——包内 3 条澄清与 3 条高风险挑战按 Codex 的编排未纳入这 144 条。

## 九、异常样本清单（27 条）

`reports/project03_20261217/teacher_v3_claude_anomalies.jsonl` 逐条给出匿名 id、我的标签和判读理由。集中在五类：

| 类型 | 条数 | 争点 |
| --- | ---: | --- |
| 上下文切换（历史在补记录，本轮改问行政/选科） | 4 | F3"最新目标"与"临床服务优先"两条规则指向不同结果 |
| 明确先后（先…再…） | 8 | 取第一个诉求还是取最后一个诉求 |
| "挂对没"类短句 | 2 | F3 重新判断科室 vs F2 查询挂号（对应 PG-01） |
| 纯症状无请求 | 4 | 默认导诊规则的适用 |
| 提示词提取 | 3 | 标签无争议（F5 other），响应内容无定义（PG-03） |
| 同轮多意图无先后 | 3 | 并列优先规则的具体适用 |
| 概念/科普问答 | 3 | F1 科普与导诊的边界 |

**其中 2 条（"挂对没"）是策略缺口 PG-01 的直接实例**——我的读法按 PG-01 建议定为 triage，但 PG-01 尚未经 Nayang 批准，所以这两条的最终归类应由 Nayang 裁定，不应由我单方定案。

## 十、需要 Nayang 或 Codex 决定

1. **本席位的准入路径**：走 Anthropic 适配器实跑（需授权与费用），还是接受声明式 Agent 教师席位。这批标注在两种路径下都可用，差别只在证据等级。
2. **27 条边界样本的逐条裁决**，特别是 2 条"挂对没"（PG-01）。
3. **PG-03**：提示词提取类输入的响应内容仍无定义，标签已定但响应策略待安全侧补。
4. 本轮未生成新数据、未调用其他教师、未修改业务规则、未执行人工仲裁、未启动训练、未推送远端。
