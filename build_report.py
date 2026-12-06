"""report.md 를 HTML 로 바꾼 뒤 Chrome 으로 PDF 를 만든다.

실행: python build_report.py [출력.pdf]   (macOS 의 Google Chrome 이 필요하다)
"""
import subprocess
import sys

import markdown

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: 'Apple SD Gothic Neo', AppleGothic, sans-serif; font-size: 10.5pt; line-height: 1.55; }
h1 { font-size: 16.5pt; }
h2 { font-size: 14pt; border-bottom: 1px solid #999; padding-bottom: 3px; margin-top: 22px; }
h3 { font-size: 11.5pt; margin-top: 16px; }
h4 { font-size: 10.5pt; margin: 14px 0 4px; }
h2, h3, h4 { break-after: avoid; page-break-after: avoid; }
p:has(+ table) { break-after: avoid; page-break-after: avoid; }
table { border-collapse: collapse; font-size: 8.5pt; margin: 8px 0; page-break-inside: avoid; }
th, td { border: 1px solid #aaa; padding: 3px 6px; }
th { background: #eee; }
img { max-width: 100%; max-height: 92mm; display: block; margin: 6px auto; page-break-inside: avoid; }
pre { background: #f3f3f3; padding: 8px; font-size: 8pt; line-height: 1.35; white-space: pre-wrap; }
pre { page-break-inside: avoid; }
code { font-size: 9pt; background: #f3f3f3; padding: 0 2px; }
pre code { font-size: inherit; padding: 0; }
blockquote { margin: 10px 0; padding: 6px 12px; border-left: 4px solid #257de0; background: #eef5fd; }
blockquote { page-break-inside: avoid; }
blockquote p { margin: 4px 0; }
"""


def to_html(markdown_text):
    body = markdown.markdown(markdown_text, extensions=["tables", "fenced_code"])
    return (f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><style>{CSS}</style></head>"
            f"<body>{body}</body></html>")


def main():
    out_pdf = sys.argv[1] if len(sys.argv) > 1 else "report.pdf"
    with open("report.md", encoding="utf-8") as f:
        html = to_html(f.read())
    with open("report.html", "w", encoding="utf-8") as f:
        f.write(html)

    # Chrome 헤드리스 인쇄로 PDF 를 만든다
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", "report.html"], check=True, capture_output=True)
    print("생성:", out_pdf)


if __name__ == "__main__":
    main()
