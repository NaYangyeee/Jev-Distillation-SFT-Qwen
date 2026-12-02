"""Render the generated Word documents to PNG pages for layout verification.

The `.docx` files in the workspace are encrypted in place, so rendering reads the
byte-for-byte `.docx.bin` copies, which hold the same content.
"""
import argparse
import sys
from io import BytesIO
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parents[1]
WORD = ROOT / 'docs' / 'paper' / 'word'
PAGES = ROOT / 'reports' / 'local_runs' / 'paper_render'


def render(path, out_dir):
    import aspose.words as word_renderer
    document = word_renderer.Document(BytesIO(path.read_bytes()))
    out_dir.mkdir(parents=True, exist_ok=True)
    options = word_renderer.saving.ImageSaveOptions(word_renderer.SaveFormat.PNG)
    options.horizontal_resolution = 144.0
    options.vertical_resolution = 144.0
    for index in range(document.page_count):
        options.page_set = word_renderer.saving.PageSet(index)
        document.save(str(out_dir / f'page-{index + 1}.png'), options)
    return document.page_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--document', action='append', default=[])
    args = parser.parse_args()
    targets = args.document or sorted(p.name for p in WORD.glob('*.docx.bin'))
    for name in targets:
        path = WORD / name if not name.startswith('.') else None
        if path is None or not path.exists():
            path = WORD / (name if name.endswith('.bin') else name + '.docx.bin')
        pages = render(path, PAGES / path.name.replace('.docx.bin', ''))
        print(f'{path.name}: {pages} pages')


if __name__ == '__main__':
    main()
