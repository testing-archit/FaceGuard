"""Build FaceGuard_Mini_Project_Report.pdf: roman-numbered front matter + body numbered from 1.

WeasyPrint cannot restart the page counter mid-document, so the front matter and the
body are laid out separately, the body's heading pages are fed into the front matter's
contents lists, and the two are joined.
"""
import re
from pathlib import Path
import weasyprint

here = Path(__file__).parent
html = (here / "mini_project_report.html").read_text()
head, rest = html.split("<body>", 1)
body_inner = rest.rsplit("</body>", 1)[0]
cut = body_inner.index('<section class="mainmatter">')
front_part, main_part = body_inner[:cut], body_inner[cut:]

main_doc = weasyprint.HTML(string=f"{head}<body>{main_part}</body></html>", base_url=str(here)).render()
pages = {}
for i, page in enumerate(main_doc.pages, start=1):
    for anchor in page.anchors:
        pages.setdefault(anchor, i)

def fill(m):
    target = m.group(1)
    return f'<a href="#{target}" data-p="{pages.get(target, "")}">'
front_html = re.sub(r'<a href="#([\w-]+)">', fill, front_part)
css = ("<style>.toc a:not([data-p=''])::after, .lot a:not([data-p=''])::after "
       "{ content: leader('.') attr(data-p) !important; }</style>")
front_doc = weasyprint.HTML(string=f"{head}{css}<body>{front_html}</body></html>", base_url=str(here)).render()

missing = [t for t in re.findall(r'<a href="#([\w-]+)">', front_part) if t not in pages and not t.startswith(("lot", "lof", "abbr", "abstract", "toc", "declaration", "ack"))]
if missing:
    print("missing anchors:", missing)
front_doc.copy(front_doc.pages + main_doc.pages).write_pdf(here.parent / "FaceGuard_Mini_Project_Report.pdf")
print("front", len(front_doc.pages), "body", len(main_doc.pages))
