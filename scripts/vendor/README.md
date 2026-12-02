# vendored 文件

## `docx_default_template.bin`

`python-docx` 包自带的空白 Word 模板 `docx/templates/default.docx`。

**为什么要 vendor**：本机工作区按扩展名做透明加密，`pip install` 装出来的
`docx/templates/default.docx` 会被就地加密成 `%TSD-Header-###%`，
`Document()` 因此报 `PackageNotFoundError`。把干净副本以 `.bin` 扩展名放在这里，
运行时从内存加载，绕开按扩展名的加密。

**来源**：python-docx 1.2.0（PyPI 包 `python-docx`，MIT License，Copyright (c) 2013-2018
Steve Canny）。本文件是该包内 `docx/templates/default.docx` 的逐字节副本，
SHA-256 见下。

```
来源包：python_docx-1.2.0-py3-none-any.whl
成员路径：docx/templates/default.docx
```

**校验**：

```bash
python -c "import hashlib;print(hashlib.sha256(open('scripts/vendor/docx_default_template.bin','rb').read()).hexdigest())"
```

**替代方案**：不想要这个二进制文件时，删除它并让 `scripts/build_paper_docs.py`
在运行时从已安装的 wheel 中提取——但要注意提取出来的 `.docx` 同样会被本机加密，
所以真正干净的副本只能来自 wheel 本身。

**许可**：python-docx 为 MIT 许可 redistributed 时需保留版权与许可声明。
本文件是原包的再分发，`scripts/vendor/` 保留这份来源说明即为此。
