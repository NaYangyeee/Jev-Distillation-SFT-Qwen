# Dev-v2 场景设计修订说明（r2）

日期：2026-12-16 · 状态：**设计修订，未生成数据** · 策略 `jev-mvp-f1f6-v1`
签署版：[dev_v2_scenario_matrix.json](dev_v2_scenario_matrix.json)（r1，2026-12-15，**未改动**）
修订版：[dev_v2_scenario_matrix_r2.json](dev_v2_scenario_matrix_r2.json)（本文件）

## 一、为什么修订

2026-12-16 的 Claude 侧首批修复给出一个硬结论：**一个语义族的三个变体必须是同一件业务事的三个说法**。首批 36 个族里有 32 个不满足——它们是"同一类别 + 同一粗主题 + 三个不同的具体业务事"，Codex 的语义筛查逐族记录了这 32 条。

r1 的 Dev-v2 设计给每个族写了**族名、类别、题材、覆盖的边界**，但**没有规定变体之间怎么变**。这正是漂移的入口：写作者可以合法地在"同一个题材"下换三件业务事，而筛查要等到生成之后才发现。

r2 给每个族补齐五项：**主体、当前诉求、关键业务事实、约束条件、变体差异轴**。这样"一个族一处境"在设计阶段就是可检查的，而不是生成后才发现。

## 二、签署版没有被改动

`distillation_mvp/p3_dev_v2.py` 用 SHA-256 钉住签署版：

```python
MATRIX = ROOT / "reports/project03_20261215/dev_v2_scenario_matrix.json"
MATRIX_SHA256 = "a30f1a92cfb576b071e4be4656cc4c075a1fc5069f787fffff517aeaee17cc04"
require(sha256(MATRIX) == MATRIX_SHA256, "Dev-v2 matrix changed")
```

本轮一度直接改写了那个文件、导致钉住值失效，已立即从 git 还原并复核：

```
签署版 SHA-256 = a30f1a92cfb576b071e4be4656cc4c075a1fc5069f787fffff517aeaee17cc04  ✅ 与钉住值一致
python -c "from distillation_mvp import p3_dev_v2; p3_dev_v2.plan()"  → 正常，status=plan_only
```

**签署版一个字节都没有动**，修订版另存一份。

## 三、r2 改了什么

### 3.1 每个族补齐五项

| 字段 | 作用 | 例（`triage_consultation_purpose`） |
| --- | --- | --- |
| `subject` | 谁在说话、谁生病 | 本人 |
| `request` | 当前最新诉求 | 没有症状，只说想做一项检查或评估，想知道该挂哪个科 |
| `facts` | 跨变体不变的关键业务事实 | 就医目的是某项检查或评估，无症状描述 |
| `constraints` | 决定意图的约束条件 | 没有已挂号记录 |
| `variant_axis` | 三个变体允许在哪变化 | 变体 1 直接问；变体 2 先说生活背景再问；变体 3 说清目的并问该挂哪一科 |

### 3.2 新增族规则

```
one_situation_per_family  三个变体同一处境：同主体、同当前诉求、同关键事实、同约束
variant_axis_only          变体只能改：语域、句式、详略、事实顺序、叙述多少、主动问还是顺口说
forbidden                  换症状或科室；加一个属于别处的第二意图；改决定意图的约束
near_duplicate_ceiling     0.80（字符二元组 Dice，与仓库阈值一致）
tags                       标签只描述该行真实具备的特征，不得为凑类别平衡而加
```

### 3.3 新增 G2 情景闸门

```json
{"id": "G2", "name": "family_situation",
 "pass": "every family holds one situation across its three variants; no variant swaps symptom, department, request or constraint",
 "note": "This is the gate the Claude tranche-1 data failed. It has to be checked by reading, not by script."}
```

其他闸门保持不变：G1 清洗零隔离、G3 冻结集重叠（只做机械比对）、G4 近重复、G5 特征配额、G6 交叉标注。

### 3.4 没有改的

族名 34 个、类别分配（triage 9 / preconsult 9 / info 8 / other 8）、条数 102、任务卡与分区方案、ID 方案、配额、开放决定项 D1–D3，**全部与 r1 一致**。r2 只增加字段与闸门，`p3_dev_v2` 读取的 `family`/`class`/`topic`/`covers` 四个键原样保留。

## 四、Codex 采纳 r2 需要改的一处

```python
MATRIX = ROOT / "reports/project03_20261215/dev_v2_scenario_matrix_r2.json"
MATRIX_SHA256 = "<r2 的 sha256>"      # b97c539189d992761a8c11c1c597fecd54ccc74c4db6e89f08e34fc0137f842b
```

改这一处即可，生成提示词 `p3_dev_v2.PROMPT` 里"每族独立创作 3 条自然中文输入，业务处境和最新目标不变，措辞、句式或上下文不同"**已经和 r2 的族规则一致**，不需要改。

## 五、下一步

- **没有生成任何 Dev-v2 数据**，也没有改正式数据分区。
- 是否生成、按 102 条完整族还是 100 条（见签署版的 D1），仍待 Nayang 批准。
- 生成时必须过 G2 情景闸门，且生成后仍要走 `p3_intake` 的机械筛查与一次独立交叉标注。

## 六、附带发现

`p3_dev_v2.PROMPT` 里已经写了两处易错边界：**行政短答必须明确服务于整理病史**、**中途改问行政后须明确回到补记录才归 preconsult**。这正好对应本侧 `policy_gap_queue.jsonl` 里的 **PG-04**（同轮多诉求的先后裁决）——策略层的缺口和生成层的提示词各自处理了一半，两边合起来才完整。PG-01、PG-02、PG-03 仍需策略侧补判例。
