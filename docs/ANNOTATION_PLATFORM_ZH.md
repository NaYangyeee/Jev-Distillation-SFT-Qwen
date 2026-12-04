# JEV 本地人工标注平台

## 开始标注

1. 在仓库根目录双击 `start_annotation.bat`，或在 PowerShell 运行 `.\start_annotation.bat`。保留启动窗口。脚本会打开浏览器，也可以直接访问 `http://127.0.0.1:8765/`。
2. 输入本次提交会使用的真实 **标注者代号**，设置至少 8 个字符的本地口令。以后用同一代号和口令进入，平台按代号恢复该批进度。本地浏览器会话有效时，可直接续标。
3. 在 **数据集** 选择 **当前标注任务**（156 条），再点 **开始 / 继续标注**。平台读取 `实验准备/handover/annotation_you.v1.jsonl`。**盲标简明指南**采用 `实验准备/handover/SECOND_ANNOTATOR_BRIEFING_ZH.md`。如需使用其他批次，点 **导入数据**，选择 JSON 或 JSONL 文件。
4. 先独立试标 20 条。阅读当前用户输入、按时间顺序呈现的对话历史、业务阶段和在途任务。选择主意图及动作，保存后继续下一条。
5. 打开 **导出** 菜单，选择 **导出标注** 下载 `blind-annotations.jsonl`，或选择 **导出待复核** 下载 `blind-review.jsonl`。下载位置取决于浏览器设置。

启动脚本通过本机 Python 运行。若启动提示缺依赖，可运行 `python -m pip install -r annotation_platform/requirements.txt` 安装 `jsonschema` 和 `PyYAML`，然后再启动。仓库已有的 `.venv/prep-deps` 可用于本地依赖。

## 标注操作

| 快捷键 | 操作 |
|---|---|
| `1` | `triage` 导诊，选择合适的就诊科室 |
| `2` | `preconsult` 预问诊，整理已发生的病情事实 |
| `3` | `info` 院内服务，处理行政和院内信息 |
| `4` | `other` 范围外，交固定范围说明处理器 |
| `5` | `CLARIFY`，当前目标无法判断时主意图为空 |
| `Enter` | 保存并进入下一条 |
| `←` / `→` | 返回上一条 / 跳过当前样本 |
| `R` | 标记待复核，需填写原因 |
| `Esc` | 恢复本条最近的保存内容，或者回到初始空表单 |

有明确主意图的普通样本可按数字键再按 `Enter`，也可以点标签和 **保存并继续**。在 **补充标注** 下可调整动作、填写备注、副意图和可接受意图。多个明确请求的主意图按用户表达的先后和当前目标确定，可接受标签集合用于记录协议允许的其他判法。知道主意图但仍缺少会影响动作的关键信息时，可以保留主意图并将动作设为 `CLARIFY`。样本质量或政策边界有疑问可点 **待复核**。F6 固定 `risk_trigger=null`、`risk_review_status=not_assessed`，临床风险疑问用备注交给专业复核。

证据（evidence）为可选项。需要时用 **添加证据** 并选中当前输入或历史中的原话。证据引用 `user_input` 或 `history.<索引>.content`，偏移按 Unicode 码点计数，起点包含、终点排除。提交试标包时同时交代标注日期和接触过的材料。22 条独立新场景按照原交付要求另行提交。[盲标交付记录](../实验准备/handover/DELIVERY_RECORD.md)

离开前先提交本条并确认页面显示已保存，再点 **暂停** 或关闭浏览器。回来时用相同代号和批次恢复。已经提交的样本可用 **上一条** 回看并修订，数据库保存已提交的修订记录。

## 保存、备份和数据结构

- 本机数据库位于 `annotation_platform/local/annotations.sqlite3`，所在目录已纳入 Git 忽略规则。通过启动窗口按 `Ctrl+C` 停止平台，再将该数据库文件复制到本地备份目录。恢复时，先停服务并保留当前数据库副本，再放回备份文件并启动。备份可能包含所有本机标注者的记录。
- 正式交付使用浏览器导出。团队成员仅共享自己的 JSONL 和材料接触声明。平台绑定本机回环地址，标注者用代号和口令进入。直接拥有操作系统文件或数据库权限的人员可以接触运行数据。
- 导入校验使用 `care-prep-v1`，接受该版本的盲标包和待标注规范记录。导出保留 `record_id`、`policy_version`、`family_id`、`inputs` 和 `input_hash`。`annotation` 使用现有研究字段，`comment` 记录备注，`review_status` 保持 `pending`。导出的 `annotation_platform` 元数据携带标注者代号、保存时间、数据集和指南版本、修订号及原数据分区。待复核包的 `annotation` 保持为空白投票，暂定判断记录在 `annotation_platform.proposed_annotation`，由复核者查看。[标注字段定义](../实验准备/config/annotation.schema.json)

## 接入研究流程

将下载的盲标包放在独立文件夹并保留原始数据。在仓库根目录用 PowerShell 运行下列命令，替换 `$annotationExport`、`$reviewerName` 并为每次运行选独立的 `$outputDir`。使用可导入 `jsonschema` 和 `yaml` 的 Python。核实左侧由真实标注者独立完成后，才声明 `--left-source human`。

```powershell
$annotationExport = 'C:\Users\YOUR_USER\Downloads\blind-annotations.jsonl'
$reviewerName = 'YOUR_REAL_ANNOTATOR_ID'
$outputDir = 'reports/local_runs/annotation-intake-local'
python -B '实验准备/merge_annotations.py' `
  --candidates '实验准备/data/candidates.canonical.jsonl' `
  --left $annotationExport --left-name $reviewerName --left-source human `
  --right '实验准备/data/annotation_nayang.v1.jsonl' `
  --right-name 'agent-as-nayang-primary-2026-12-02' --right-source agent `
  --output $outputDir
```

只要交回的已完成标注不足 156 条，就在末尾加 `--partial-diagnostic`。归并会核对样本集合、输入指纹、标注字段和可记录的身份。示例中的右侧来自 AI 辅助首遍，因此配对记录进入待审队列，`human_approved.jsonl` 为空符合来源规则。已有负责人书面出处声明适用于原有组内重测（test–retest）。这次独立人工盲标单独保留真实身份、接触声明和交付文件。[第二标注者交付记录](../实验准备/handover/DELIVERY_RECORD.md)

```powershell
python -B '实验准备/build_disagreement_list.py' `
  --candidates '实验准备/data/candidates.canonical.jsonl' `
  --unresolved "$outputDir/unresolved.jsonl" `
  --agreement "$outputDir/agreement.json" `
  --output "$outputDir/adjudication"
```

研究侧使用归并或仲裁后完成来源审核的规范记录。对指定的训练侧人工金标，按协议评估教师历史响应和做校准。留出集按冻结分区用于最终评估。SFT（监督微调）在审批和场景族/语义簇分区后另行准备，只使用合格训练分区。根目录 `intent_lab.py export-sft` 使用旧工程 schema，`train_qlora.py` 读取 `prompt` / `completion` JSONL。研究标注包先走上述归并和分区入口，后续 SFT 需要适配研究 schema 的转换。当前平台的交付点是原始投票 JSONL 和待复核信息。[研究运行手册](../实验准备/RUNBOOK.md)

## 实现与验收

MVP 采用 Python 本地 HTTP 服务、原生 HTML/CSS/JavaScript 和 SQLite，复用现有 CARE 输入、标签和注释结构连接归并工具。标注页接收批内编号、当前话语、历史和业务上下文，以及当前会话自己的进度与标注状态。研究记录 ID 和输入指纹在下载的交付包中用于归并。盲标接口仅投影协议允许的字段，导入文件名、教师参考和场景归组留在研究侧。

| 路径 | 职责 |
|---|---|
| `start_annotation.bat` | Windows 启动入口 |
| `annotation_platform/server.py` | 本地 HTTP、身份会话、受限样本展示、保存和导出入口 |
| `annotation_platform/store.py` | 导入校验、批次识别、SQLite 持久化、进度恢复和导出 |
| `annotation_platform/static/` | 单样本工作台、快捷键、字段编辑与进度 |
| `annotation_platform/local/` | 本机运行数据 |

SQLite 记录数据集版本、样本、标注者和本机登录会话，以及按标注者分别保存的进度、标注和修订。Bearer 会话凭据用于浏览器恢复访问。重复导入按数据内容识别批次，原始文件由导入过程只读打开。验收清单如下。

- 独立模拟数据库走完浏览器导入、标注、持久化、恢复与导出。
- 只读检查当前 156 条包的样本、上下文和输入指纹，并验证导出接口与项目归并兼容。
- 检查重复和无效记录、盲标字段可见性、会话隔离及既有离线测试。

### 实测记录

- 2026-12-04 在 Windows 用 `start_annotation.bat --no-browser` 启动，首页、CSS、JavaScript 和默认批次接口均返回 HTTP 200。真实工作库包含 156 条候选和 0 条标注。
- 只读检查通过。盲标交接包 156 条、规范候选 156 条、训练候选池 156 条及新增场景 22 条均符合导入条件。另用临时库逐条核对 156 条交接样本，其中 53 条带历史。界面投影与原始输入逐条一致，交接包 SHA-256 前后一致，且未写入投票。
- Chromium 端到端通过。导入 1,000 条隔离模拟样本，提交 6 条并标记 1 条待复核。浏览器关闭和服务重启后恢复位置。验证四种意图、澄清、多轮、多意图、Unicode 证据、风险待复核、无效数据、重复导入与提交、并发修改保护、账号隔离、盲标字段投影、两类 JSONL 导出及归并字段校验。5 次常规保存并进到下一条分别为 34、36、34、35、33 毫秒。这是本机样本测试结果。[模拟界面截图](../annotation_platform/mvp-screenshot.png)
- 测试可用 `node annotation_platform/test_browser.mjs` 重跑。需要 Node.js 22 或更高版本，以及本机 Chrome 或 Edge。可在命令末尾增加路径保存模拟界面截图。
- 现有离线回归通过。根目录 `test_pipeline.py` 8 项，研究目录 `test_preparation.py` 38 项。
- 既有归并与分歧清单命令使用空人工包在临时目录演练，待定 156 条，批准 0 条。已比对 7 份候选、历史标注及冻结分区文件的 SHA-256，演练前后相同。

### 后续开发任务

当前本地工作台负责单机盲标及交付。后续任务包括跨设备协作、教师预测查看和曝光史、分歧仲裁界面、一致性统计、待标注筛选，以及满足正式审批的金标导出。跨设备访问需要部署范围和权限规则。训练数据适配依赖研究侧分区、审批和泄漏审计。当前的断点恢复覆盖已提交标注和最近访问位置。离开前先保存编辑中的表单。
