"""Minimal Markdown -> DOCX converter for the technical report.

Supported: # ## ### headings, paragraphs, **bold**, *italic*, `code`, bullet (- ) and numbered (1. ) lists,
pipe tables, fenced code blocks, images  ![caption](path), block quotes (> ) rendered as shaded notes,
and a [[PAGEBREAK]] marker.
"""
import re
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor

INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`]+`)")

def add_runs(par, text, size=None):
    for part in INLINE.split(text):
        if not part: continue
        if part.startswith("**") and part.endswith("**"): r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`") and part.endswith("`"): r = par.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2: r = par.add_run(part[1:-1]); r.italic = True
        else: r = par.add_run(part)
        if size and not (part.startswith("`")): r.font.size = Pt(size)

def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), color); tcPr.append(shd)

def convert(md: str, out: Path, base: Path, title: str, subtitle: str):
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    for s in doc.sections: s.left_margin = s.right_margin = Inches(0.9); s.top_margin = s.bottom_margin = Inches(0.8)
    # title block
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title); r.bold = True; r.font.size = Pt(20)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for line in subtitle.split("\n"): p.add_run(line + "\n").font.size = Pt(11)
    lines = md.split("\n"); i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip() == "[[PAGEBREAK]]": doc.add_page_break(); i += 1; continue
        if ln.startswith("```"):
            j = i + 1; code = []
            while j < len(lines) and not lines[j].startswith("```"): code.append(lines[j]); j += 1
            p = doc.add_paragraph(); r = p.add_run("\n".join(code)); r.font.name = "Consolas"; r.font.size = Pt(8.5)
            p.paragraph_format.left_indent = Inches(0.2); i = j + 1; continue
        m = re.match(r"(#{1,3}) (.*)", ln)
        if m: doc.add_heading(m.group(2), level=len(m.group(1))); i += 1; continue
        m = re.match(r"!\[(.*)\]\((.*)\)", ln.strip())
        if m:
            path = (base / m.group(2)).resolve()
            if path.exists():
                doc.add_picture(str(path), width=Inches(6.3)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; rr = c.add_run(m.group(1)); rr.italic = True; rr.font.size = Pt(9)
            else:
                p = doc.add_paragraph(); r = p.add_run(f"[figure not available: {m.group(2)}]"); r.bold = True; r.font.color.rgb = RGBColor(0xB0, 0x30, 0x30)
            i += 1; continue
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"\|[\s:|-]+\|", lines[i + 1]):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"\|[\s:|-]+\|$", lines[i].strip()): rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
            for ri, row in enumerate(rows):
                for ci, cell in enumerate(row):
                    c = t.cell(ri, ci); c.text = ""; add_runs(c.paragraphs[0], cell, size=8.5)
                    if ri == 0:
                        shade(c, "D9E2F3")
                        for r_ in c.paragraphs[0].runs: r_.bold = True
            doc.add_paragraph(); continue
        if ln.startswith("> "):
            block = []
            while i < len(lines) and lines[i].startswith(">"): block.append(lines[i][1:].strip()); i += 1
            t = doc.add_table(rows=1, cols=1); t.style = "Table Grid"; c = t.cell(0, 0); shade(c, "FFF4D6"); c.text = ""
            add_runs(c.paragraphs[0], " ".join(block), size=10); doc.add_paragraph(); continue
        m = re.match(r"(\s*)- (.*)", ln)
        if m: p = doc.add_paragraph(style="List Bullet"); add_runs(p, m.group(2)); i += 1; continue
        m = re.match(r"\d+\. (.*)", ln)
        if m: p = doc.add_paragraph(style="List Number"); add_runs(p, m.group(1)); i += 1; continue
        if not ln.strip(): i += 1; continue
        para = [ln]; i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"(#|\||- |\d+\. |> |!\[|```)", lines[i]): para.append(lines[i]); i += 1
        p = doc.add_paragraph(); add_runs(p, " ".join(para))
    doc.save(out)
