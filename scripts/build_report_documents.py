"""Build the editable Word report and its source-driven layout.

The Markdown file is the single source of truth for body text.  Run this
script without --toc-map first, convert the DOCX to PDF, resolve the body
page of each level-2 heading with resolve_report_toc.py, then run this
script again with --toc-map.  No data, model, or holdout label is accessed.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
SOURCE = REPORT_DIR / "员工离职预测实验报告_正式稿.md"
OUTPUT_DOCX = REPORT_DIR / "员工离职预测实验报告.docx"
OUTPUT_MD = REPORT_DIR / "员工离职预测实验报告_排版源稿.md"
TOC_MAP = REPORT_DIR / "toc_pages.json"
IMAGE_DIR = REPORT_DIR / "figures"

BLACK = RGBColor(0, 0, 0)
GRAY = RGBColor(0x59, 0x59, 0x59)
HEADER_SHADE = "F2F2F2"
CODE_SHADE = "F7F7F7"


def set_run_font(run, size=12, bold=False, italic=False, east="宋体",
                 ascii_font="Times New Roman", color=BLACK):
    run.font.name = ascii_font
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    r_fonts.set(qn("w:ascii"), ascii_font)
    r_fonts.set(qn("w:hAnsi"), ascii_font)
    r_fonts.set(qn("w:eastAsia"), east)


def set_paragraph_format(paragraph, style="body", space_before=0, space_after=0,
                         line_spacing=1.5, first_line_indent=None):
    pf = paragraph.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    pf.first_line_indent = first_line_indent
    if style == "body":
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif style == "center":
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif style == "left":
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT


def add_plain_paragraph(doc, text="", style="body", size=12, bold=False,
                        align=None, indent=True, space_before=0, space_after=0,
                        line_spacing=1.5, east="宋体", ascii_font="Times New Roman",
                        color=BLACK, keep_with_next=False):
    paragraph = doc.add_paragraph()
    if align == "center":
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "left":
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    elif align == "right":
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    else:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if style == "body" else WD_ALIGN_PARAGRAPH.LEFT
    set_paragraph_format(
        paragraph,
        style=style,
        space_before=space_before,
        space_after=space_after,
        line_spacing=line_spacing,
        first_line_indent=Pt(24) if indent else None,
    )
    if text:
        run = paragraph.add_run(text)
        set_run_font(run, size=size, bold=bold, east=east, ascii_font=ascii_font, color=color)
    paragraph.paragraph_format.keep_with_next = keep_with_next
    return paragraph


def add_inline_runs(paragraph, text, size=12, base_bold=False, color=BLACK):
    """Handle **bold**, `code`, and *italic* without a general Markdown engine."""
    token = re.compile(r"(\*\*.*?\*\*|`.*?`)")
    for part in token.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) >= 4:
            inner = part[2:-2]
            if "`" in inner:
                add_inline_runs(paragraph, inner, size=size, base_bold=True, color=color)
            else:
                run = paragraph.add_run(inner)
                set_run_font(run, size=size, bold=True, color=color)
        elif part.startswith("`") and part.endswith("`") and len(part) >= 2:
            run = paragraph.add_run(part[1:-1])
            set_run_font(run, size=max(size - 1, 9), bold=base_bold, east="宋体",
                         ascii_font="Consolas", color=color)
        else:
            run = paragraph.add_run(part)
            set_run_font(run, size=size, bold=base_bold, color=color)


def add_body_paragraph(doc, text):
    paragraph = doc.add_paragraph()
    add_inline_runs(paragraph, text, size=12)
    set_paragraph_format(
        paragraph,
        style="body",
        space_before=0,
        space_after=0,
        line_spacing=1.35,
        first_line_indent=Pt(24),
    )
    if "SHA-256" in text or "http" in text:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return paragraph


def add_caption(doc, text, kind="figure"):
    paragraph = doc.add_paragraph()
    add_inline_runs(paragraph, text, size=10.5)
    set_paragraph_format(
        paragraph,
        style="caption",
        space_before=3 if kind == "figure" else 3,
        space_after=10 if kind == "figure" else 4,
        line_spacing=1.0,
        first_line_indent=None,
    )
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if kind == "table":
        paragraph.paragraph_format.keep_with_next = True
    return paragraph


def add_heading(doc, text, level):
    # 14 pt Song bold for all subheadings, following the course PDF.
    paragraph = doc.add_paragraph(style=f"Heading {level}")
    run = paragraph.add_run(text)
    set_run_font(run, size=14, bold=True, color=BLACK)
    set_paragraph_format(
        paragraph,
        style="left",
        space_before=12 if level == 2 else 7,
        space_after=6 if level == 2 else 3,
        line_spacing=1.15,
        first_line_indent=None,
    )
    paragraph.paragraph_format.keep_with_next = True
    return paragraph


def add_page_break(doc):
    paragraph = doc.add_paragraph()
    from docx.enum.text import WD_BREAK
    paragraph.add_run().add_break(WD_BREAK.PAGE)


def add_page_number_field(paragraph):
    run = paragraph.add_run("第 ")
    set_run_font(run, size=9, color=GRAY)
    field_run = paragraph.add_run()
    set_run_font(field_run, size=9, color=GRAY)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for element in (begin, instr, separate, text, end):
        field_run._r.append(element)
    run2 = paragraph.add_run(" 页")
    set_run_font(run2, size=9, color=GRAY)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def set_section_page_start(section, start=1):
    sect_pr = section._sectPr
    pg_num = sect_pr.find(qn("w:pgNumType"))
    if pg_num is None:
        pg_num = OxmlElement("w:pgNumType")
        sect_pr.append(pg_num)
    pg_num.set(qn("w:start"), str(start))
    pg_num.set(qn("w:fmt"), "decimal")


def set_header_bottom_border(paragraph):
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), "A6A6A6")
    p_bdr.append(bottom)
    p_pr.append(p_bdr)


def prepare_document():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.3)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)
    section.header_distance = Cm(1.1)
    section.footer_distance = Cm(1.1)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK
    r_pr = normal._element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    r_fonts.set(qn("w:ascii"), "Times New Roman")
    r_fonts.set(qn("w:hAnsi"), "Times New Roman")
    r_fonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)

    for name in ("Heading 1", "Heading 2", "Heading 3"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(14)
        style.font.bold = True
        style.font.color.rgb = BLACK
        style.paragraph_format.keep_with_next = True

    doc.core_properties.title = "基于分类模型比较与集成学习的员工离职概率预测研究"
    doc.core_properties.subject = "模式识别与机器学习课程项目报告"
    doc.core_properties.author = "待补充"
    return doc


def parse_front_matter(text):
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    meta_text = text[3:end]
    body = text[end + 4:]
    meta = {}
    for line in meta_text.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, body.lstrip("\n")


def add_cover(doc, meta):
    for _ in range(3):
        add_plain_paragraph(doc, "", indent=False, line_spacing=1.0)
    p = add_plain_paragraph(doc, "模式识别与机器学习", size=15, bold=True, align="center",
                            indent=False, east="宋体", ascii_font="Times New Roman", line_spacing=1.2)
    p = add_plain_paragraph(doc, "课程项目报告", size=15, bold=True, align="center",
                            indent=False, east="宋体", ascii_font="Times New Roman", line_spacing=1.2)
    add_plain_paragraph(doc, "", indent=False, line_spacing=1.0)
    title = meta.get("title", "")
    if "的" in title:
        title = title.replace("的", "的\n", 1)
    p = add_plain_paragraph(doc, title, size=24, bold=True, align="center",
                            indent=False, east="宋体", ascii_font="Times New Roman", line_spacing=1.25)
    add_plain_paragraph(doc, "", indent=False, line_spacing=1.0)
    add_plain_paragraph(doc, meta.get("subtitle", ""), size=15, bold=False, align="center",
                        indent=False, east="宋体", ascii_font="Times New Roman", color=GRAY, line_spacing=1.2)
    add_plain_paragraph(doc, "", indent=False, line_spacing=1.0)
    # A restrained horizontal rule made from underscores is robust in every renderer.
    add_plain_paragraph(doc, "────────────────────────────────────────────", size=11, align="center",
                        indent=False, color=GRAY, line_spacing=1.0)
    add_plain_paragraph(doc, "", indent=False, line_spacing=1.0)

    rows = [
        ("课程名称", meta.get("course", "")),
        ("项目主题", meta.get("project", "")),
        ("学生姓名", meta.get("student", "")),
        ("学　　号", meta.get("student_id", "")),
        ("完成日期", meta.get("date", "")),
        ("版本状态", meta.get("version", "")),
    ]
    table = doc.add_table(rows=0, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for label, value in rows:
        cells = table.add_row().cells
        cells[0].width = Cm(3.4)
        cells[1].width = Cm(10.8)
        for cell, text, bold in ((cells[0], label, True), (cells[1], value, False)):
            cell.width = Cm(3.4) if cell is cells[0] else Cm(10.8)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.space_before = Pt(4)
            paragraph.paragraph_format.space_after = Pt(4)
            paragraph.paragraph_format.line_spacing = 1.0
            run = paragraph.add_run(text)
            set_run_font(run, size=11, bold=bold, color=BLACK)
    # Remove table borders for a clean cover information block.
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "nil")
        borders.append(element)
    tbl_pr.append(borders)
    add_plain_paragraph(doc, "", indent=False, line_spacing=1.0)


def add_toc(doc, headings, toc_map):
    add_plain_paragraph(doc, "目　录", size=18, bold=True, align="center", indent=False,
                        east="宋体", ascii_font="Times New Roman", line_spacing=1.2)
    add_plain_paragraph(doc, "", indent=False, line_spacing=1.0)
    for heading in headings:
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.left_indent = Cm(0.0)
        paragraph.paragraph_format.space_before = Pt(2)
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.paragraph_format.line_spacing = 1.0
        tab_stops = paragraph.paragraph_format.tab_stops
        tab_stops.add_tab_stop(Cm(15.8), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        run = paragraph.add_run(heading)
        set_run_font(run, size=12, bold=False, color=BLACK)
        number = toc_map.get(heading, "0")
        run = paragraph.add_run("\t" + str(number))
        set_run_font(run, size=12, bold=False, color=BLACK)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=80, right=80):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.find(qn("w:tcMar"))
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for name, value in (("top", top), ("bottom", bottom), ("start", left), ("end", right)):
        element = tc_mar.find(qn(f"w:{name}"))
        if element is None:
            element = OxmlElement(f"w:{name}")
            tc_mar.append(element)
        element.set(qn("w:w"), str(value))
        element.set(qn("w:type"), "dxa")


def set_table_three_line(table):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    edges = {
        "top": ("single", "12"),
        "bottom": ("single", "12"),
        "left": ("nil", "0"),
        "right": ("nil", "0"),
        "insideH": ("single", "4"),
        "insideV": ("nil", "0"),
    }
    for edge, (val, sz) in edges.items():
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), val)
        element.set(qn("w:sz"), sz)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "000000")
        borders.append(element)
    tbl_pr.append(borders)


TABLE_WIDTHS = {
    1: [1.2, 5.5, 4.5, 3.0],
    2: [1.2, 4.0, 2.6, 4.0, 2.8],
    3: [3.8, 2.0, 1.8, 2.2, 2.2, 2.5],
    4: [1.2, 4.0, 4.2, 1.8, 1.8, 1.8],
    5: [6.0, 5.0, 4.0],
    6: [4.3, 2.0, 2.2, 2.6, 2.8],
    7: [8.5, 3.0, 3.0],
    8: [1.2, 3.8, 2.0, 2.3, 2.3, 2.3],
    9: [1.2, 4.0, 2.6, 4.0, 2.8],
    10: [1.5, 3.0, 3.5, 3.0],
}
TABLE_FONT_SIZES = {2: 9.0, 4: 8.7, 9: 8.5}


def add_table(doc, rows, table_index):
    if not rows:
        return
    header = rows[0]
    body = rows[1:]
    table = doc.add_table(rows=1, cols=len(header))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.allow_autofit = False
    set_table_three_line(table)
    table_font_size = TABLE_FONT_SIZES.get(table_index, 9.0)
    widths = TABLE_WIDTHS.get(table_index, [15.5 / len(header)] * len(header))
    if len(widths) != len(header):
        widths = [15.5 / len(header)] * len(header)
    for j, width in enumerate(widths):
        table.columns[j].width = Cm(width)
    tbl_pr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    header_row = table.rows[0]
    tr_pr = header_row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    cant_split = OxmlElement("w:cantSplit")
    cant_split.set(qn("w:val"), "true")
    tr_pr.append(cant_split)
    for j, text in enumerate(header):
        cell = header_row.cells[j]
        cell.width = Cm(widths[j])
        set_cell_shading(cell, HEADER_SHADE)
        set_cell_margins(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.0
        run = paragraph.add_run(text)
        set_run_font(run, size=9.5 if table_font_size >= 9.0 else table_font_size + 0.5, bold=True, color=BLACK)
    for row in body:
        table_row = table.add_row()
        tr_pr = table_row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        cant_split.set(qn("w:val"), "true")
        tr_pr.append(cant_split)
        for j, text in enumerate(row):
            cell = table_row.cells[j]
            cell.width = Cm(widths[j])
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if re.match(r"^[\d.,%+\-–—]+$", text.strip() or "") else WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.0
            add_inline_runs(paragraph, text, size=table_font_size)
    if len(rows) <= 8:
        for table_row in table.rows[:-1]:
            for cell in table_row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True
    # small gap after the table
    add_plain_paragraph(doc, "", indent=False, line_spacing=0.6)


def add_image(doc, alt, path):
    if not path.is_file():
        add_body_paragraph(doc, f"[图片缺失：{path.name}]")
        return
    with Image.open(path) as image:
        width_px, height_px = image.size
    max_width = 15.5
    max_height = 11.5
    height = max_width * height_px / width_px
    width = max_width
    if height > max_height:
        height = max_height
        width = height * width_px / height_px
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.first_line_indent = None
    run = paragraph.add_run()
    run.add_picture(str(path), width=Cm(width), height=Cm(height))


def add_code_block(doc, lines):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Cm(0.3)
    paragraph.paragraph_format.right_indent = Cm(0.3)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.paragraph_format.first_line_indent = None
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), CODE_SHADE)
    p_pr.append(shd)
    for i, line in enumerate(lines):
        if i:
            paragraph.add_run().add_break()
        run = paragraph.add_run(line)
        set_run_font(run, size=9, east="宋体", ascii_font="Consolas", color=BLACK)


def add_equation(doc, lines):
    for i, line in enumerate(lines):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(3 if i == 0 else 0)
        paragraph.paragraph_format.space_after = Pt(3 if i == len(lines) - 1 else 0)
        paragraph.paragraph_format.line_spacing = 1.15
        paragraph.paragraph_format.first_line_indent = None
        run = paragraph.add_run(line)
        set_run_font(run, size=11.5, east="宋体", ascii_font="Cambria Math", color=BLACK)


def add_note(doc, text):
    paragraph = doc.add_paragraph()
    add_inline_runs(paragraph, text, size=10.5, color=GRAY)
    paragraph.paragraph_format.left_indent = Cm(0.6)
    paragraph.paragraph_format.right_indent = Cm(0.3)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.paragraph_format.line_spacing = 1.2
    paragraph.paragraph_format.first_line_indent = None
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "18")
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), "BFBFBF")
    p_bdr.append(left)
    p_pr.append(p_bdr)


def parse_table(lines):
    rows = []
    for line in lines:
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            continue
        rows.append(cells)
    return rows


def render_body(doc, body, toc_map):
    lines = body.splitlines()
    i = 0
    table_index = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped == "<!-- pagebreak -->":
            add_page_break(doc)
            i += 1
            continue
        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i].rstrip())
                i += 1
            if i < len(lines):
                i += 1
            add_code_block(doc, code_lines)
            continue
        if stripped == "::: equation":
            equation_lines = []
            i += 1
            while i < len(lines) and lines[i].strip() != ":::":
                equation_lines.append(lines[i].strip())
                i += 1
            if i < len(lines):
                i += 1
            add_equation(doc, equation_lines)
            continue
        if stripped.startswith("## "):
            add_heading(doc, stripped[3:].strip(), 2)
            i += 1
            continue
        if stripped.startswith("### "):
            add_heading(doc, stripped[4:].strip(), 3)
            i += 1
            continue
        if stripped.startswith("!["):
            match = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
            if match:
                alt, filename = match.group(1), match.group(2)
                add_image(doc, alt, (REPORT_DIR / filename).resolve())
            i += 1
            continue
        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].rstrip())
                i += 1
            rows = parse_table(table_lines)
            if rows:
                table_index += 1
                add_table(doc, rows, table_index)
            continue
        if stripped.startswith("**图") or stripped.startswith("**表"):
            add_caption(doc, stripped, kind="figure" if stripped.startswith("**图") else "table")
            i += 1
            continue
        if stripped.startswith(">"):
            add_note(doc, stripped[1:].strip())
            i += 1
            continue
        # Ordinary body paragraph.  Sources are intentionally one paragraph per line.
        add_body_paragraph(doc, stripped)
        i += 1


def add_header_footer_sections(doc):
    # The initial section is the cover.  Its footer is intentionally blank.
    cover = doc.sections[0]
    cover.footer.is_linked_to_previous = False

    # The TOC section has no page number.
    toc_section = doc.sections[1]
    toc_section.footer.is_linked_to_previous = False

    # The body section starts at page 1 and carries the report header/footer.
    body_section = doc.sections[2]
    body_section.footer.is_linked_to_previous = False
    body_section.header.is_linked_to_previous = False
    set_section_page_start(body_section, 1)
    footer_p = body_section.footer.paragraphs[0]
    add_page_number_field(footer_p)
    header_p = body_section.header.paragraphs[0]
    header_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header_p.paragraph_format.space_after = Pt(0)
    run = header_p.add_run("模式识别与机器学习课程项目报告")
    set_run_font(run, size=9, color=GRAY)
    set_header_bottom_border(header_p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--toc-map", type=Path, default=TOC_MAP)
    parser.add_argument("--output", type=Path, default=OUTPUT_DOCX)
    args = parser.parse_args()

    source = SOURCE.read_text(encoding="utf-8")
    meta, body = parse_front_matter(source)
    headings = re.findall(r"^## (.+)$", body, flags=re.MULTILINE)
    toc_map = json.loads(args.toc_map.read_text(encoding="utf-8")) if args.toc_map.exists() else {}
    toc_map = {heading: toc_map.get(heading, toc_map.get(heading.replace(" ", ""), "0")) for heading in headings}

    doc = prepare_document()
    add_cover(doc, meta)
    doc.add_section(WD_SECTION.NEW_PAGE)
    add_toc(doc, headings, toc_map)
    doc.add_section(WD_SECTION.NEW_PAGE)
    add_header_footer_sections(doc)
    render_body(doc, body, toc_map)
    doc.save(args.output)
    # Keep a rendered-source snapshot beside the original Markdown so that the
    # report bundle remains self-describing without duplicating the parser.
    OUTPUT_MD.write_text(source, encoding="utf-8")
    print("Saved", args.output, "with", len(headings), "TOC entries")


if __name__ == "__main__":
    main()
