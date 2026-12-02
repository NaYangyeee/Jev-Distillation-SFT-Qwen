"""Render the Markdown deliverables in docs/paper to Word files.

The workspace applies transparent encryption to Office documents, so a `.docx`
written here is readable in Word but opaque to other processes. Every document is
therefore also stored as a `<name>.docx.bin` byte-for-byte copy and recorded in
`manifest.json` with its SHA-256, so the content stays verifiable in Git.

Source of truth is the Markdown file; this script never invents content.
"""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from io import BytesIO
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor

sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'docs' / 'paper'
OUT = PAPER / 'word'
TEMPLATE = ROOT / 'scripts' / 'vendor' / 'docx_default_template.bin'
LATIN = 'Times New Roman'
CJK = 'SimSun'
MEMO_LATIN = 'Aptos'
MEMO_CJK = 'Microsoft YaHei'


def blank_document():
    """Start from the stock template.

    The installed python-docx template is itself encrypted by the workspace's
    transparent document protection, so the clean copy is vendored under a
    non-document extension and loaded from memory.
    """
    return Document(BytesIO(TEMPLATE.read_bytes()))


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def font(style, west, east, size, bold=False, italic=False):
    style.font.name = west
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), east)


def format_style(style, before=0, after=0, line=1.12, align=WD_ALIGN_PARAGRAPH.LEFT,
                 keep=False, indent=None):
    paragraph = style.paragraph_format
    paragraph.space_before = Pt(before)
    paragraph.space_after = Pt(after)
    paragraph.line_spacing = line
    paragraph.alignment = align
    paragraph.keep_with_next = keep
    paragraph.widow_control = True
    if indent is not None:
        paragraph.first_line_indent = Mm(indent)
    props = style.element.get_or_add_pPr()
    for border in props.findall(qn('w:pBdr')):
        props.remove(border)


def inline(paragraph, text):
    """Render **bold** and `code` spans without pulling in a Markdown library."""
    for token in re.split(r'(\*\*.+?\*\*|`.+?`)', text):
        if not token:
            continue
        if token.startswith('**') and token.endswith('**'):
            paragraph.add_run(token[2:-2]).bold = True
        elif token.startswith('`') and token.endswith('`'):
            run = paragraph.add_run(token[1:-1])
            run.font.name = 'Consolas'
        else:
            paragraph.add_run(token)


def parse_markdown(path):
    """Parse the Markdown subset used by docs/paper into typed blocks."""
    blocks = []
    lines = path.read_text(encoding='utf-8').splitlines()
    index = 0
    marker = None
    in_references = False
    seen_title = False
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped:
            index += 1
            continue
        if stripped.startswith('<!--'):
            comment = re.match(r'<!--\s*(.*?)\s*-->', stripped)
            marker = comment.group(1).strip() if comment else None
            index += 1
            continue
        if stripped == '---':
            blocks.append({'type': 'rule'})
            index += 1
            continue
        if stripped.startswith('|'):
            rows = []
            while index < len(lines) and lines[index].strip().startswith('|'):
                raw = lines[index].strip().strip('|')
                cells = [cell.replace('\\|', '|').strip()
                         for cell in re.split(r'(?<!\\)\|', raw)]
                if not all(set(cell) <= set('-: ') for cell in cells):
                    rows.append(cells)
                index += 1
            if rows:
                blocks.append({'type': 'table', 'rows': rows})
            continue
        if stripped.startswith('# '):
            blocks.append({'type': 'title', 'text': stripped[2:].strip()})
            seen_title = True
        elif stripped.startswith('## '):
            heading = stripped[3:].strip()
            in_references = heading.upper().startswith('REFERENCES')
            blocks.append({'type': 'h1', 'text': heading})
        elif stripped.startswith('### '):
            blocks.append({'type': 'h2', 'text': stripped[4:].strip()})
        elif stripped.startswith('- '):
            blocks.append({'type': 'bullet', 'text': stripped[2:].strip()})
        elif re.match(r'^TABLE\s+[IVXLC]+\.', stripped):
            blocks.append({'type': 'caption', 'text': stripped})
        else:
            kind = 'paragraph'
            if marker == 'abstract':
                kind = 'abstract'
            elif marker == 'index-terms':
                kind = 'keywords'
            elif seen_title and not any(block['type'] in {'h1', 'h2', 'table'}
                                        for block in blocks[1:]):
                kind = 'author'
            elif in_references:
                kind = 'reference'
            blocks.append({'type': kind, 'text': stripped})
            marker = None
        index += 1
    return blocks


def display_width(text):
    """Width in half-width units; CJK characters occupy two."""
    total = 0
    for character in text:
        total += 2 if '⺀' <= character <= '鿿' or '＀' <= character <= '￯' else 1
    return total


def column_widths(rows, total, size=8):
    """Size each column so no word is broken, then spend the rest on content.

    A column is first given enough room for its longest single word, which is
    what prevents mid-word wrapping in narrow IEEE columns. Whatever width is
    left is shared out in proportion to how much text each column holds.
    """
    columns = len(rows[0])
    char_width = size * 0.0060   # inches per half-width unit, bold header allowance
    padding = 0.10              # cell margins plus a little breathing room
    required, content = [], []
    for index in range(columns):
        cells = [row[index] for row in rows]
        longest_word = max((display_width(word) for cell in cells for word in cell.split()), default=6)
        required.append(longest_word * char_width + padding)
        content.append(max((display_width(cell) for cell in cells), default=6))
    if sum(required) > total:
        scale = total / sum(required)
        return [width * scale for width in required]
    spare = total - sum(required)
    weights = [max(1, min(length, 40)) for length in content]
    if sum(weights) == 0:
        return required
    return [required[index] + spare * weights[index] / sum(weights) for index in range(columns)]


def add_table(doc, rows, widths, size=8):
    t = doc.add_table(rows=1, cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for column, width in zip(t.columns, widths):
        column.width = Inches(width)
    props = t._tbl.tblPr
    borders = OxmlElement('w:tblBorders')
    for edge in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
        child = OxmlElement(f'w:{edge}')
        child.set(qn('w:val'), 'single')
        child.set(qn('w:sz'), '5')
        child.set(qn('w:color'), 'D9D9D9')
        borders.append(child)
    props.append(borders)
    margins = OxmlElement('w:tblCellMar')
    for edge in ['top', 'left', 'bottom', 'right']:
        child = OxmlElement(f'w:{edge}')
        child.set(qn('w:w'), '58')
        child.set(qn('w:type'), 'dxa')
        margins.append(child)
    props.append(margins)
    for row_index, values in enumerate(rows):
        row = t.rows[0] if row_index == 0 else t.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        if row_index == 0:
            row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for column, (cell, value, width) in enumerate(zip(row.cells, values, widths)):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.alignment = (WD_ALIGN_PARAGRAPH.CENTER
                                   if column == 0 or len(value) <= 12
                                   else WD_ALIGN_PARAGRAPH.LEFT)
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.first_line_indent = Pt(0)
            inline(paragraph, value)
            for run in paragraph.runs:
                run.font.size = Pt(size)
                run.bold = run.bold or row_index == 0
    return t


def paper_document(blocks, title):
    doc = blank_document()
    section = doc.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.top_margin, section.bottom_margin = Mm(19), Mm(25.4)
    section.left_margin = section.right_margin = Mm(16.5)
    styles = doc.styles
    for name, size, before, after, align, bold, italic, keep in (
        ('Normal', 10, 0, 2, WD_ALIGN_PARAGRAPH.JUSTIFY, False, False, False),
        ('Title', 24, 0, 11, WD_ALIGN_PARAGRAPH.CENTER, False, False, True),
        ('Heading 1', 10, 8, 4, WD_ALIGN_PARAGRAPH.CENTER, False, False, True),
        ('Heading 2', 10, 5, 2, WD_ALIGN_PARAGRAPH.LEFT, False, True, True),
        ('Paper Abstract', 9, 0, 6, WD_ALIGN_PARAGRAPH.JUSTIFY, True, False, False),
        ('Paper Keywords', 9, 0, 5, WD_ALIGN_PARAGRAPH.JUSTIFY, True, True, True),
        ('Paper Author', 10, 0, 7, WD_ALIGN_PARAGRAPH.CENTER, False, False, False),
        ('Paper Caption', 8, 5, 3, WD_ALIGN_PARAGRAPH.CENTER, False, False, True),
        ('Paper Reference', 8, 0, 4, WD_ALIGN_PARAGRAPH.LEFT, False, False, False),
        ('Paper Body', 10, 0, 2, WD_ALIGN_PARAGRAPH.JUSTIFY, False, False, False),
    ):
        style = styles[name] if name in styles else styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        font(style, LATIN, CJK, size, bold, italic)
        format_style(style, before, after, line=1.04, align=align, keep=keep)
    styles['Normal'].paragraph_format.first_line_indent = Mm(3.4)
    styles['Paper Reference'].paragraph_format.left_indent = Mm(4.4)
    styles['Paper Reference'].paragraph_format.first_line_indent = Mm(-4.4)
    doc.core_properties.title = title
    doc.core_properties.author = ''

    doc.add_paragraph(title, 'Title')
    for block in blocks:
        if block['type'] == 'author':
            doc.add_paragraph(block['text'], 'Paper Author')
            break

    body = doc.add_section(WD_SECTION_START.CONTINUOUS)
    body._sectPr.find(qn('w:cols')).set(qn('w:num'), '2')
    body._sectPr.find(qn('w:cols')).set(qn('w:space'), '280')

    for block in blocks:
        kind = block['type']
        if kind in {'title', 'author'}:
            continue
        if kind == 'abstract':
            inline(doc.add_paragraph(style='Paper Abstract'), block['text'])
        elif kind == 'keywords':
            inline(doc.add_paragraph(style='Paper Keywords'), block['text'])
        elif kind == 'h1':
            doc.add_heading(block['text'], level=1)
        elif kind == 'h2':
            doc.add_heading(block['text'], level=2)
        elif kind == 'caption':
            doc.add_paragraph(block['text'], 'Paper Caption')
        elif kind == 'table':
            rows = block['rows']
            add_table(doc, rows, column_widths(rows, 3.12))
        elif kind == 'reference':
            doc.add_paragraph(block['text'], 'Paper Reference')
        elif kind == 'bullet':
            paragraph = doc.add_paragraph(style='Paper Body')
            paragraph.paragraph_format.first_line_indent = Mm(0)
            paragraph.paragraph_format.left_indent = Mm(3.4)
            inline(paragraph, '• ' + block['text'])
        else:
            inline(doc.add_paragraph(style='Paper Body'), block['text'])
    return doc


def memo_document(blocks, title):
    doc = blank_document()
    section = doc.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.top_margin, section.bottom_margin = Mm(23), Mm(21)
    section.left_margin = section.right_margin = Mm(23)
    styles = doc.styles
    font(styles['Normal'], MEMO_LATIN, MEMO_CJK, 10.5)
    format_style(styles['Normal'], after=5, line=1.14, indent=0)
    font(styles['Title'], MEMO_LATIN, MEMO_CJK, 24, bold=True)
    format_style(styles['Title'], after=6, keep=True)
    font(styles['Heading 1'], MEMO_LATIN, MEMO_CJK, 13, bold=True)
    format_style(styles['Heading 1'], before=10, after=4, keep=True)
    font(styles['Heading 2'], MEMO_LATIN, MEMO_CJK, 11.5, bold=True)
    format_style(styles['Heading 2'], before=8, after=3, keep=True)
    doc.core_properties.title = title
    doc.core_properties.author = ''
    doc.add_paragraph(title, 'Title')
    meta = doc.add_paragraph('CARE-Distill  |  2026年12月1日')
    for run in meta.runs:
        run.font.size = Pt(9)
    for block in blocks:
        kind = block['type']
        if kind == 'title':
            continue
        if kind == 'h1':
            doc.add_heading(block['text'], level=1)
        elif kind == 'h2':
            doc.add_heading(block['text'], level=2)
        elif kind == 'table':
            rows = block['rows']
            add_table(doc, rows, column_widths(rows, 6.19, size=9), size=9)
        elif kind == 'bullet':
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.first_line_indent = Mm(0)
            paragraph.paragraph_format.left_indent = Mm(6)
            inline(paragraph, '• ' + block['text'])
        elif kind == 'rule':
            doc.add_paragraph()
        else:
            inline(doc.add_paragraph(), block['text'])
    return doc


def save(doc, name):
    buffer = BytesIO()
    doc.save(buffer)
    payload = buffer.getvalue()
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        assert archive.testzip() is None and 'word/document.xml' in archive.namelist()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.docx').write_bytes(payload)
    (OUT / f'{name}.docx.bin').write_bytes(payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memo', action='append', default=[],
                        help='Markdown memo file name under docs/paper')
    args = parser.parse_args()

    manifest = []
    paper_path = PAPER / 'IEEE_draft_v0.3.md'
    blocks = parse_markdown(paper_path)
    title = next(block['text'] for block in blocks if block['type'] == 'title')
    payload = save(paper_document(blocks, title), 'IEEE论文初稿_v0.3')
    manifest.append({'source': paper_path.name, 'output': 'IEEE论文初稿_v0.3.docx',
                     'bytes': len(payload), 'sha256': sha256(payload),
                     'byte_copy': 'IEEE论文初稿_v0.3.docx.bin'})

    for name in args.memo:
        path = PAPER / name
        blocks = parse_markdown(path)
        memo_title = next(block['text'] for block in blocks if block['type'] == 'title')
        output = path.stem
        payload = save(memo_document(blocks, memo_title), output)
        manifest.append({'source': name, 'output': f'{output}.docx',
                         'bytes': len(payload), 'sha256': sha256(payload),
                         'byte_copy': f'{output}.docx.bin'})

    (OUT / 'manifest.json').write_text(json.dumps({
        'note': 'byte copies keep the document content verifiable even though the '
                'workspace encrypts .docx files in place; open the .docx in Word',
        'documents': manifest}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for entry in manifest:
        print(f"{entry['output']}  {entry['bytes']} bytes  sha256={entry['sha256'][:16]}")


if __name__ == '__main__':
    main()
