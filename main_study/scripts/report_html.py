"""Render a Markdown report to one self-contained HTML file (figures embedded as base64).

    python scripts/report_html.py "reports/Confirmatory results and recommendations.md"
"""
import base64
import re
import sys
from pathlib import Path

import markdown

CSS = """
body{font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;max-width:920px;margin:2.5rem auto;padding:0 1.2rem;color:#1d1d1f;background:#fff}
h1{font-size:1.9rem;line-height:1.2}h2{margin-top:2.4rem;border-bottom:1px solid #e3e3e3;padding-bottom:.3rem}h3{margin-top:1.8rem}
table{border-collapse:collapse;width:100%;margin:1rem 0;font-size:.93rem}th,td{border:1px solid #e3e3e3;padding:.45rem .6rem;vertical-align:top;text-align:left}
th{background:#f6f6f7}img{max-width:100%;height:auto;display:block;margin:.6rem 0}td img{max-width:430px}
code{background:#f3f3f4;padding:.1rem .3rem;border-radius:4px;font-size:.88em}blockquote{color:#555;border-left:3px solid #ddd;margin-left:0;padding-left:1rem}
@media (prefers-color-scheme:dark){body{background:#151516;color:#e9e9ea}th{background:#232325}th,td{border-color:#333}code{background:#262628}img{background:#fff;border-radius:4px}}
"""


def main(md_path):
    md_path = Path(md_path)
    html = markdown.markdown(md_path.read_text(encoding="utf-8"), extensions=["tables"])

    def embed(m):
        src = (md_path.parent / m.group(2)).resolve()
        data = base64.b64encode(src.read_bytes()).decode()
        return f'{m.group(1)}"data:image/png;base64,{data}"'
    html = re.sub(r'(<img[^>]*?src=)"([^"]+\.png)"', embed, html)
    title = re.search(r"<h1>(.*?)</h1>", html)
    out = md_path.with_suffix(".html")
    out.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                   f'<title>{title.group(1) if title else md_path.stem}</title><style>{CSS}</style></head><body>{html}</body></html>',
                   encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
