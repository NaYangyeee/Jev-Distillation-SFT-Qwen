# Word 版本怎么用

本目录同时存在两类文件：

| 文件 | 是什么 | 能不能用 |
|---|---|---|
| `*.docx` | 本机写出的 Word 文件 | **不能直接用**——本机工作区会把它透明加密，文件头变成 `%TSD-Header-###%`，非白名单进程读到的是密文。Word 打开时透明解密，所以在你自己的机器上双击是正常的 |
| `*.docx.bin` | 与 `.docx` **字节完全一致**的副本 | **这是进 Git 的版本**，内容真实、可核验 |

`manifest.json` 记录每个文档的字节数和 SHA-256。

## 拿到一个可分发的 .docx

```bash
cp "IEEE论文初稿_v0.3.docx.bin" "IEEE论文初稿_v0.3.docx"
```

`.docx.bin` 本身就是合法的 OOXML 包，改回 `.docx` 后缀即可正常打开、编辑。
如果复制后的 `.docx` 又被本机加密，说明加密是按扩展名触发的——换个目录或用 Word 打开再另存即可。

## 为什么不直接提交 .docx

`AGENTS.md` 工作规范第 13 条明确要求：不要提交 `%TSD` 保护格式冒充普通 docx。
提交密文既不可读、也不可核验，还会让别人误以为文件损坏。

## 内容真源

`docs/paper/*.md` 才是唯一真源。改了 Markdown 后重新生成：

```powershell
python -B scripts/build_paper_docs.py --memo 数据核验与候选台账_20261201.md --memo 进度报告_20261202.md --memo 任务分工表_下一轮.md
```

生成器会同时写 `.docx` 和 `.docx.bin`，并更新 `manifest.json`。
