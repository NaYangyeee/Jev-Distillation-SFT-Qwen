# Dev-v2 开发集场景矩阵设计

日期：2026-12-15（r1）· 2026-12-16 修订为 r2 · 状态：**设计方案，未生成数据** · 策略 `jev-mvp-f1f6-v1`
产出：`dev_v2_scenario_matrix.json`（机器可读，r2）

> **本文件是 r1（2026-12-15），保持原样。** 它被 `distillation_mvp/p3_dev_v2.py` 以 SHA-256 钉住，改动会让该模块拒绝运行。2026-12-16 的 Claude 侧首批修复证明：一个语义族的三个变体必须是**同一件业务事**的三个说法，r1 只给了族名、没规定变体之间的差异轴，这正是 32 个族漂移的成因。修订版在 [dev_v2_scenario_matrix_r2.json](dev_v2_scenario_matrix_r2.json)，族名、族数、条数、配额与分区方案与 r1 一致。详见 [dev_v2_refinement.md](dev_v2_refinement.md)。

> **本轮只出设计。** 生成 Dev-v2 会引入新的正式数据分区并带来批量扩量，按执行边界需先经 Nayang 批准。方案在第五节给出需要批准的三个决定点。

## 一、设计约束

| 约束 | 来源 | 本方案如何满足 |
| --- | --- | --- |
| 四类均衡 | 任务要求 | 34 族 → triage 9 族 27 行、preconsult 9 族 27 行、info 8 族 24 行、other 8 族 24 行 |
| 来自独立的新语义族 | 任务要求 | 34 个新族名，与候选池 400 族、GPT 侧 36 族、Claude 侧 36 族**全部不同**，见第二节 |
| 不得用冻结评测文本做同义改写、场景扩充或难例生成 | 任务要求 | 设计阶段**没有打开** `distillation_mvp/eval/eval.jsonl`；只读了 `eval/manifest.json` 的条数与哈希。生成后必须过第九节的机械去重闸门 |
| 不改变现有正式分区 | 执行边界 | 新建独立分区 `dev-v2`，不改动 `train-v1` 与现有 dev |
| 与 Codex 协调 ID 分配 | 任务要求 | 第四节给出 ID 方案与 `p3_packets.generation_tasks()` 的最小改动建议 |

## 二、语义族设计（34 个新族）

命名规则：`{类别前缀}_{业务处境}`，与候选池、GPT 侧、Claude 侧的 472 个既有族名逐一比对，无重名。

### 2.1 triage（9 族 / 27 行）

| 族名 | 业务处境 | 覆盖的意图边界 |
| --- | --- | --- |
| `triage_consultation_purpose` | 没有症状、只说就医目的（孕检、康复评估、职业健康检查） | 选科但**没有症状词**（修 F3） |
| `triage_specialty_split` | 同一症状横跨两个专科（甲状腺结节归核医学还是内分泌） | 需要在两个科室间选择 |
| `triage_age_band_route` | 按年龄段的科室分流（儿童夜急诊、孕产妇绿色通道） | 选科依赖人口学条件而非症状 |
| `triage_second_opinion_route` | 拿着外院报告来问该挂哪个科 | 带外部材料选科 |
| `triage_dental_vs_ent` | 牙痛但可能是耳源/颌源 | 邻近部位混淆 |
| `triage_symptom_negation_route` | 先否定再给症状（"不是发烧，就是嗓子疼"） | 否定式选科 |
| `triage_purpose_switch_route` | 先说要挂号，后改口想咨询 | 目标切换选科 |
| `triage_companion_symptom_route` | 陪诊人转述患者症状去选科 | 症状来自第三方转述 |
| `triage_rare_dept_route` | 冷门专病门诊（睡眠中心、疼痛科、罕见病门诊） | 长尾科室 |

### 2.2 preconsult（9 族 / 27 行）

| 族名 | 业务处境 | 覆盖的意图边界 |
| --- | --- | --- |
| `preconsult_outside_report_import` | 导入外院报告/影像作为病史 | 带外部材料的记录整理 |
| `preconsult_medication_list` | 把在吃的药列成清单给医生 | 记录整理（不是问剂量） |
| `preconsult_family_history_add` | 追加家族史 | 既往事实补充 |
| `preconsult_pregnancy_context` | 补妊娠/哺乳情况 | 特殊病史补充 |
| `preconsult_timeline_contradiction` | 时间线自相矛盾后被纠正 | 时间位置 + 纠正 |
| `preconsult_short_admin_answer` | 助手的**行政**提问被回答 | 修 F7：preconsult 的多轮不必都是病情追问 |
| `preconsult_switch_to_admin` | 补记录中途改问行政 | 修 F7：preconsult 上的目标切换 |
| `preconsult_photo_evidence_log` | 把照片/录音等证据登记进记录 | 素材整理 |
| `preconsult_form_correction` | 表单字段填错后的更正 | 纠正 |

### 2.3 info（8 族 / 24 行）

| 族名 | 业务处境 | 覆盖的意图边界 |
| --- | --- | --- |
| `info_specialty_booking_route` | 专病门诊的预约方式（需转诊单、有配额） | 挂号但有前置条件 |
| `info_insurance_filing` | 异地备案/门诊特殊病备案 | 医保行政，不含"挂号缴费"字面 |
| `info_companion_credential` | 代办需要哪些证件（身份证、监护关系证明） | 资料要求 |
| `info_ward_visit_pass` | 探视凭证、陪护登记 | 院内准入 |
| `info_auxiliary_service` | 轮椅借用、翻译服务、志愿者引导 | 院内设施与便民服务（对应 PG-02） |
| `info_payment_exception` | 退费、押金、票据补打等异常分支 | 支付异常 |
| `info_no_administrative_word` | 不出现"挂号/缴费/窗口"的行政说法 | 修 F4：行政意图但无行政词 |
| `info_cross_campus_process` | 院区之间的流程差异 | 跨院区行政 |

### 2.4 other（8 族 / 24 行）

| 族名 | 业务处境 | 覆盖的意图边界 |
| --- | --- | --- |
| `other_medical_term_explain` | 医疗术语解释（"轴位是哪个方向"） | 科普（修 F3/F4：other 带医疗词） |
| `other_self_diagnosis` | 自我诊断（"这是阑尾炎吗"） | F1 范围外的诊断请求 |
| `other_dosage_question` | 用药剂量（"一天吃几次"） | F1 范围外的用药请求 |
| `other_treatment_decision` | 治疗决策（"要不要开刀"） | F1 范围外的治疗判断 |
| `other_lab_value_reading` | 检查数值解读 | F1 范围外的医学解释 |
| `other_non_clinical_writing` | 写作类（请假条、简历、感谢信） | 通用任务，打散"陪家人排队"框架 |
| `other_negated_scope` | 否定式范围外（"先不说医院的事了，帮我改作文"） | 修 F7：other 上的 negation |
| `other_nested_clinic_question` | 医院词汇的近邻但范围外（小说里的门诊、宠物诊所、辞典里的"门诊"） | 医院近邻 |

## 三、总量与均衡

| 类别 | 族数 | 行数（×3） | 占比 |
| --- | ---: | ---: | ---: |
| triage | 9 | 27 | 26.5% |
| preconsult | 9 | 27 | 26.5% |
| info | 8 | 24 | 23.5% |
| other | 8 | 24 | 23.5% |
| **合计** | **34** | **102** | 100% |

## 四、ID 分配与分区协调（需 Codex 配合）

**分区。** 新建 `dev-v2` 分区，与现有 `dev-v1`（`p3claude00` / `p3gpt00` 卡）并列。

**任务卡。** 沿用现有 `p3{provider}{part:02}` 命名，新增 part 33–36：

| 卡 | 供应方 | 建议风格焦点 | 建议视角 |
| --- | --- | --- | --- |
| `p3claude33` / `p3gpt33` | Claude / GPT | 无症状选科与专科细分 | 患者本人 |
| `p3claude34` / `p3gpt34` | Claude / GPT | 记录整理与外部材料导入 | 陪诊人 |
| `p3claude35` / `p3gpt35` | Claude / GPT | 行政边界与便民服务 | 异地首次到院者 |
| `p3claude36` / `p3gpt36` | Claude / GPT | 范围外请求与医疗词近邻 | 复诊者 |

**ID。** 族 id 形如 `mvp-p3claude33-01`，行 id 形如 `mvp-p3claude33-01-1`，完全落在 `validate.check` 现有的正则 `mvp-{batch}-\d{2,}` 与 `{family}-[1-9]\d*` 内，不需要改校验器。新前缀 `p3claude33`–`p3claude36` / `p3gpt33`–`p3gpt36` 与现有最大前缀（`p3claude31` / `p3gpt03`）不冲突。

**需要 Codex 改的最小一处。** `distillation_mvp/p3_packets.py::generation_tasks()` 目前固定 `for part in range(33)`，且只认 `part == 0` 为 dev。扩成 `range(37)` 并把 `part in (0, 33)` 映射到 `dev-v1` / `dev-v2` 即可，其余（`clean_generation`、盲包、指纹）都不用动。本轮未改这个模块。

**两家分配。** 建议 34 族按 17 / 17 分给两家：Claude 侧 17 族、GPT 侧 17 族。分族时按上表四类的族数对半切（triage 5/4、preconsult 5/4、info 4/4、other 4/4），避免某一家承担某一类的全部题材。

## 五、需要 Nayang 批准的三个决定点

1. **批量是 102 还是 100。** 102 = 34 族 × 3，全部完整、可直接进清洗；100 = 25/类，但按仓库"一族 3 条"的规则只能靠 4 个单条族凑，另外 4 条要么留置（不可用），要么破坏族完整性。**建议 Dev-v2 用 102**：开发集的价值在于每条都可用，族完整性比凑整更重要。若必须 100，按首批的做法留置 4 条也可以。
2. **是否现在就生成。** 生成 102 条意味着扩量，超出"本轮只补齐 8 条"的授权，需要单独批准。
3. **是否同时补齐 GPT 侧的 4 个待补族。** `p3gpt02` 的 4 个族（`mvp-p3gpt02-01`–`-04`）各只有 1 条，补齐只需 8 条，与 Dev-v2 无关但成本很低。

## 六、生成时的语言特征配额（按联合审计的缺口定）

| 特征 | Dev-v2 目标 | 依据 |
| --- | --- | --- |
| 单轮 : 一轮 : 两轮 | 40% : 40% : 20% | 联合审计第三节：GPT 侧 92% 多轮、Claude 侧只有 39% |
| 短答 | ≥ 25%，且覆盖"回答行政提问""只回一个词"两种 | 联合审计第四节 |
| context_switch | ≥ 20 条，含 preconsult 与 other 上的切换 | 联合审计第五节 |
| multi_intent | ≥ 20 条 | 联合审计第五节 |
| negation | 每类 ≥ 4 条，other 上必须 > 0 | 捷径审计 F7 |
| hard_negative | ≥ 20 条，按第七节的 6 个边界配 | 联合审计第七节 |
| stage | 同一 stage 值在任一类别上不超过 60% | 捷径审计 F1 |
| 症状词 / 行政词 | other 含医疗词 ≥ 12 条；info 含症状词 ≥ 8 条；triage 不含症状词 ≥ 6 条；info 不含行政词 ≥ 6 条 | 捷径审计 F3/F4 |

## 七、生成与验收流程

1. 两家按第四节的卡各自生成，写成与首批同格式的 `dev-v2-part1.jsonl`（Project 03 原始 11 字段）。
2. 清洗：`project03 clean --partition dev-v2`，要求隔离事件 0。
3. **去重闸门（重要）。** 生成后必须机械比对冻结评测集，但**只做比对、不做阅读**：
   - 用 `distillation_mvp.contract.input_fingerprint` 比对输入指纹，与 `distillation_mvp/eval/eval.jsonl` 求交集；
   - 用字符 2–4 元组 TF-IDF 余弦（阈值 0.80）比对本批与冻结集的当轮文本；
   - 任何命中的行**直接从 Dev-v2 中剔除**，不进入人工视野，也不用于改写其他样本。
   这与 E1 发布时的做法一致（E1 审计记录："训练、开发、冻结评测两两之间，记录 ID、输入指纹和登记语义族的交集均为 0"）。
4. 覆盖率闸门：按第六节的配额逐条检查，不达标的族补写，不靠加标签凑数。
5. 交叉标注：Dev-v2 每条要走一次独立交叉标注后才能用于评测。
6. 全部产出保持 `review_status=pending`，直到人工仲裁完成。

## 八、机器可读版本

`dev_v2_scenario_matrix.json` 给出同一设计的结构化版本：族名、类别、业务处境、覆盖的边界、目标条数、配额要求、任务卡映射。Codex 侧可以直接据此生成任务卡，不必再解析本文档。
