# 本机环境注意事项（2026-12-01 记录）

本文件记录在 Nayang 接手环境上实测到的两个会影响产物的行为，避免下一轮重复踩坑。

## 1. 办公文档被透明加密（%TSD）

工作区对新建的 Office 文档做透明加密，文件头变成 `%TSD-Header-###%`：

| 扩展名 | 是否被加密 | 备注 |
|---|---|---|
| `.docx`、`.pdf` | **是，持久** | Word 打开时透明解密，人能正常看；其他进程读到的是密文 |
| `.md`、`.txt`、`.json`、`.jsonl`、`.bin`、`.dat`、`.zip` | 否（`.md` 可能有数秒的短暂加密窗口） | 之后自动恢复 |

实测结果：仓库内任何目录都受影响，`%TEMP%` 不受影响；判定依据是扩展名，与是否在仓库内无关。

### 由此产生的四条规则

1. **不要用 Python 读仓库里的 `.docx` 来判断内容**，读到的是密文，会误判文件损坏。
2. **Word 交付物必须留一份原文副本**：仓库里的 `docs/paper/word/*.docx.bin` 与 `.docx` 字节完全一致，
   `docs/paper/word/manifest.json` 记录 SHA-256，因此内容在 Git 里可核验。
3. **写完要校验读回**：`实验准备/care_contract.py` 的 `write_verified()` 写入后轮询读回，
   字节一致才算写成功，避免程序"写完立刻读"读到短暂加密的内容。`write_json` / `write_jsonl` 已默认走这条路径。
4. **归档 docx 不编辑**（见 `AGENTS.md` 的工程与安全规范）：若需要从用户提供的原始 ZIP
   恢复有效 Word 内容，用 `python scripts/restore_docx_index.py --source-zip <原始ZIP>`，
   不要提交 `%TSD` 保护格式冒充普通 docx。

### 已知的连带影响

`pip install python-docx` 装出来的 `docx/templates/default.docx` 本身也会被加密，
导致 `Document()` 报 `PackageNotFoundError`。本仓库的解法是把干净模板以
`.bin` 扩展名放在 `scripts/vendor/docx_default_template.bin`，运行时从内存加载。

## 2. Python 环境

- 全局解释器是 Python 3.11.9（`C:\Users\l8889\AppData\Local\Programs\Python\Python311\python.exe`）。
- 准备依赖装在 `.venv/prep-deps`（`--target` 方式安装，`.venv/` 已在 `.gitignore` 内），
  运行时需要把该目录加入 `PYTHONPATH`：

```bash
export PYTHONPATH="$(pwd)/.venv/prep-deps"
python -B -m unittest -v test_pipeline.py
cd 实验准备 && python -B -m unittest -v test_preparation.py
```

- 论文文档构建额外需要 `python-docx`（已装入 `.venv/prep-deps`），
  版面渲染自检额外需要 `aspose-words`（仅用于生成 PNG 校验图，不进入仓库产物）。
- `requirements-prep.txt` 只声明 CPU 准备依赖，**不要**把 `python-docx` / `aspose-words` 写进去；
  它们是文档工具，不是研究准备依赖。

## 3. 文档与 Word 的单一真源

`docs/paper/*.md` 是所有论文与进度文档的**唯一真源**；Word 版本由
`python -B scripts/build_paper_docs.py --memo <文件名.md> ...` 生成。
修改内容请改 Markdown 后重新生成，不要直接改 Word。

## 2026-12-03 项目 Skill 的本机读取差异

本机 `skills/list` 扫描到了仓库中 Skill 的正确路径，但读取时返回 UTF-8 错误。同一内容在临时工作区通过官方校验并能被识别。项目文件可经部分正常读取工具取得，本机 Python 最后一次读到的 Skill 未返回 `%TSD` 文件头，因此暂不能断定 App Server 报错时的字节来源。该工作树的自动发现仍未通过。恢复工作时可显式指向项目 Skill 路径并提供读取上下文，如果正文仍不可读，从技术交接和任务分工表继续，并记录读取阻塞。保留受管环境设置。
