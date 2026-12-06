"""report.md → report.html → PDF 변환.
실행: python build_report.py [출력.pdf]

보고서의 수치는 손으로 적지 않고 results/*.csv 에서 가져온다(실행 결과와 어긋나지 않게).
  {{table:이름|열1=머리글1,열2=머리글2|조건열=값}}   CSV 를 표로 (열 선택·머리글 바꾸기·행 조건은 생략 가능)
  {{val:이름|조건열=값,조건열=값|열|형식}}           CSV 의 값 하나 (조건·형식은 생략 가능, 조건에 맞는 행은 정확히 1개여야 함)
  조건은 '열=값'(같음) 또는 '열~값'(포함)
  {{pivot:이름|행 열|열 열|값 열|머리글 앞말}}        긴 형식 CSV 를 행×열 표로
"""
import re
import subprocess
import sys

import markdown
import pandas as pd

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
out_pdf = sys.argv[1] if len(sys.argv) > 1 else "report.pdf"


def rows(name, cond):
    t = pd.read_csv(f"results/{name}.csv")
    for c in filter(None, cond.split(",")):
        col, op, value = re.match(r"(.+?)([=~])(.*)", c).groups()      # = 같음, ~ 포함
        t = t[t[col].astype(str) == value] if op == "=" else t[t[col].astype(str).str.contains(value, regex=False)]
    return t


def fmt(v, spec=""):
    if isinstance(v, str):
        return v
    if pd.isna(v):
        return "–"
    if spec:
        return format(v, spec)
    if float(v).is_integer():
        return f"{int(v):,}"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.1f}" if abs(v) >= 100 else f"{v:#.3g}".rstrip(".")   # 유효숫자 3자리


def table(m):
    name, cols, cond = (m.group(1).split("|") + ["", ""])[:3]
    t = rows(name, cond)
    pairs = [c.partition("=")[::2] for c in cols.split(",")] if cols else [(c, c) for c in t.columns]
    lines = ["| " + " | ".join(label or col for col, label in pairs) + " |", "|" + "---|" * len(pairs)]
    lines += ["| " + " | ".join(fmt(row[col]) for col, _ in pairs) + " |" for _, row in t.iterrows()]
    return "\n".join(lines)


def pivot(m):
    name, index, columns, values, prefix = m.group(1).split("|")
    t = pd.read_csv(f"results/{name}.csv").pivot(index=index, columns=columns, values=values)
    header = [index] + [f"{prefix}{c}" for c in t.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join([fmt(i)] + [fmt(v) for v in row]) + " |" for i, row in zip(t.index, t.to_numpy())]
    return "\n".join(lines)


def val(m):
    name, cond, col, spec = (m.group(1).split("|") + [""])[:4]
    t = rows(name, cond)
    assert len(t) == 1, f"{m.group(0)}: 조건에 맞는 행이 {len(t)}개"
    return fmt(t[col].iloc[0], spec)


text = open("report.md", encoding="utf-8").read()
text = re.sub(r"\{\{val:(.+?)\}\}", val, text)
text = re.sub(r"\{\{table:(.+?)\}\}", table, text)
text = re.sub(r"\{\{pivot:(.+?)\}\}", pivot, text)
assert "{{" not in text, "치환되지 않은 자리가 남아 있음"

html_body = markdown.markdown(text, extensions=["tables", "fenced_code"])
css = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: 'Apple SD Gothic Neo', AppleGothic, sans-serif; font-size: 10.5pt; line-height: 1.55; }
h1 { font-size: 16.5pt; } h2 { font-size: 14pt; border-bottom: 1px solid #999; padding-bottom: 3px; margin-top: 22px; }
h3 { font-size: 11.5pt; margin-top: 16px; } h4 { font-size: 10.5pt; margin: 14px 0 4px; }
h2, h3, h4 { break-after: avoid; page-break-after: avoid; }
table { border-collapse: collapse; font-size: 8.5pt; margin: 8px 0; page-break-inside: avoid; }
th, td { border: 1px solid #aaa; padding: 3px 6px; } th { background: #eee; }
img { max-width: 100%; max-height: 92mm; display: block; margin: 6px auto; page-break-inside: avoid; }
pre { background: #f3f3f3; padding: 8px; font-size: 8pt; line-height: 1.35; white-space: pre-wrap; }
pre { page-break-inside: avoid; }
code { font-size: 9pt; background: #f3f3f3; padding: 0 2px; }
pre code { font-size: inherit; padding: 0; }
blockquote { margin: 10px 0; padding: 6px 12px; border-left: 4px solid #257de0; background: #eef5fd; }
blockquote { page-break-inside: avoid; }
blockquote p { margin: 4px 0; }
"""
html = (f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><style>{css}</style></head>"
        f"<body>{html_body}</body></html>")
open("report.html", "w", encoding="utf-8").write(html)

# Chrome 헤드리스 인쇄로 PDF 생성 (pandoc/LaTeX 없이 가능)
subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={out_pdf}", "report.html"], check=True, capture_output=True)
print("생성:", out_pdf)
