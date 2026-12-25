# -*- coding: utf-8 -*-
"""Khung định dạng báo cáo Word (tách từ script báo cáo thực hành SERS/Quang điện tử của Đoàn).

Chỉ giữ phần KHUNG: A4, lề 3,5/2/3/3 cm, Times New Roman 13, giãn dòng 1,5, thụt đầu dòng 1 cm,
tiêu đề chương/mục, hình (chú thích dưới), bảng (chú thích trên, header lặp lại), trường mục lục,
danh mục hình/bảng tự động, công thức OMML. Nội dung do build_report_docx.py đọc từ file Markdown.
"""

import os
import re
from lxml import etree
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

FIG_DIR = ""

BLACK_HEX = "000000"
RED_TITLE_HEX = "C00000"
HDR_BG_HEX = "F2F2F2"
ZEBRA_HEX = "FAFAFA"
BORDER_HEX = "BFBFBF"

BLACK = RGBColor(0x00, 0x00, 0x00)
RED_TITLE = RGBColor(0xC0, 0x00, 0x00)
MUTED = RGBColor(0x33, 0x33, 0x33)
TEXT_CLR = RGBColor(0x00, 0x00, 0x00)

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
CONTENT_WIDTH_CM = 15.5


def fmt_vi(val, digits=2):
    """Format float with Vietnamese decimal comma."""
    s = f"{val:.{digits}f}"
    return s.replace(".", ",")


def fmt_sci_vi(val, digits=2):
    """Format small positive number in scientific notation with Vietnamese comma."""
    if val == 0:
        return "0"
    exp = int(re.search(r"e([+-]\d+)", f"{val:.{digits}e}").group(1))
    mant = val / (10.0 ** exp)
    return f"{fmt_vi(mant, digits)} × 10^{{{exp}}}"


# ---------------------------------------------------------------------------
# Low-level OOXML helpers
# ---------------------------------------------------------------------------
def set_run_font(run, name="Times New Roman", size_pt=13, bold=None, italic=None, color=None):
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), name)
    if size_pt is not None:
        run.font.size = Pt(size_pt)
        szCs = rPr.find(qn("w:szCs"))
        if szCs is None:
            szCs = OxmlElement("w:szCs")
            rPr.append(szCs)
        szCs.set(qn("w:val"), str(int(round(size_pt * 2))))
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def set_section_margins(section):
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3.5)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(3.0)
    section.bottom_margin = Cm(3.0)
    section.header_distance = Cm(1.27)
    section.footer_distance = Cm(1.27)


def set_section_pg_num(section, fmt="decimal", start=1):
    sectPr = section._sectPr
    pgNum = sectPr.find(qn("w:pgNumType"))
    if pgNum is None:
        pgNum = OxmlElement("w:pgNumType")
        sectPr.append(pgNum)
    pgNum.set(qn("w:fmt"), fmt)
    if start is not None:
        pgNum.set(qn("w:start"), str(start))


def add_cover_page_border(section, color=BLACK_HEX, sz="12", space="24"):
    sectPr = section._sectPr
    old = sectPr.find(qn("w:pgBorders"))
    if old is not None:
        sectPr.remove(old)
    pgBorders = OxmlElement("w:pgBorders")
    pgBorders.set(qn("w:offsetFrom"), "page")
    for side in ("top", "left", "bottom", "right"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "double")
        b.set(qn("w:sz"), sz)
        b.set(qn("w:space"), space)
        b.set(qn("w:color"), color)
        pgBorders.append(b)
    sectPr.append(pgBorders)


def remove_page_borders(section):
    sectPr = section._sectPr
    old = sectPr.find(qn("w:pgBorders"))
    if old is not None:
        sectPr.remove(old)


def set_paragraph_bottom_border(p, color=BLACK_HEX, sz="4", space="3"):
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single")
    b.set(qn("w:sz"), sz)
    b.set(qn("w:space"), space)
    b.set(qn("w:color"), color)
    pBdr.append(b)
    pPr.append(pBdr)


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:shd"))
    if old is not None:
        tcPr.remove(old)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=55, bottom=55, left=80, right=80):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:tcMar"))
    if old is not None:
        tcPr.remove(old)
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        m = OxmlElement(f"w:{side}")
        m.set(qn("w:w"), str(val))
        m.set(qn("w:type"), "dxa")
        tcMar.append(m)
    tcPr.append(tcMar)


def set_table_borders(table, color=BORDER_HEX, sz="4"):
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="8" w:space="0" w:color="{BLACK_HEX}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{BLACK_HEX}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_table_grid_borders(table, color="555555", sz="4"):
    """Full box grid borders matching faculty self-evaluation table template."""
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def remove_table_borders(table):
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="none"/><w:bottom w:val="none"/>'
        f'  <w:left w:val="none"/><w:right w:val="none"/>'
        f'  <w:insideH w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_table_fixed_widths(table, col_widths_cm):
    total_dxa = sum(int(round(w * 566.9291339)) for w in col_widths_cm)
    tblPr = table._tbl.tblPr
    old_w = tblPr.find(qn("w:tblW"))
    if old_w is not None:
        tblPr.remove(old_w)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)

    old_l = tblPr.find(qn("w:tblLayout"))
    if old_l is not None:
        tblPr.remove(old_l)
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)

    old_grid = table._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        table._tbl.remove(old_grid)
    tblGrid = OxmlElement("w:tblGrid")
    for w in col_widths_cm:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w * 566.9291339))))
        tblGrid.append(gc)
    table._tbl.insert(1, tblGrid)

    for row in table.rows:
        for idx, w in enumerate(col_widths_cm):
            tcPr = row.cells[idx]._tc.get_or_add_tcPr()
            old_tcW = tcPr.find(qn("w:tcW"))
            if old_tcW is not None:
                tcPr.remove(old_tcW)
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:w"), str(int(round(w * 566.9291339))))
            tcW.set(qn("w:type"), "dxa")
            tcPr.append(tcW)


def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def add_word_field(paragraph, instr_text, font_size=12, color=TEXT_CLR, italic=False, placeholder=""):
    r_begin = paragraph.add_run()
    set_run_font(r_begin, size_pt=font_size, color=color, italic=italic)
    fc_begin = OxmlElement("w:fldChar")
    fc_begin.set(qn("w:fldCharType"), "begin")
    fc_begin.set(qn("w:dirty"), "true")
    r_begin._r.append(fc_begin)

    r_instr = paragraph.add_run()
    set_run_font(r_instr, size_pt=font_size, color=color, italic=italic)
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr_text} "
    r_instr._r.append(it)

    r_sep = paragraph.add_run()
    set_run_font(r_sep, size_pt=font_size, color=color, italic=italic)
    fc_sep = OxmlElement("w:fldChar")
    fc_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fc_sep)

    r_val = paragraph.add_run(placeholder)
    set_run_font(r_val, size_pt=font_size, color=color, italic=italic)

    r_end = paragraph.add_run()
    set_run_font(r_end, size_pt=font_size, color=color, italic=italic)
    fc_end = OxmlElement("w:fldChar")
    fc_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fc_end)


def set_update_fields_on_open(doc):
    settings = doc.settings.element
    upd = settings.find(qn("w:updateFields"))
    if upd is None:
        upd = OxmlElement("w:updateFields")
        settings.append(upd)
    upd.set(qn("w:val"), "true")


def set_toc_style_formatting(doc, style_name, size_pt, bold=False, left_cm=0.0, space_before=2, space_after=2, color=TEXT_CLR):
    try:
        st = doc.styles[style_name]
    except KeyError:
        st = doc.styles.add_style(style_name, 1)
    st.font.name = "Times New Roman"
    st.font.size = Pt(size_pt)
    st.font.bold = bold
    st.font.color.rgb = color
    rPr = st._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), "Times New Roman")
    szCs = rPr.find(qn("w:szCs"))
    if szCs is None:
        szCs = OxmlElement("w:szCs")
        rPr.append(szCs)
    szCs.set(qn("w:val"), str(int(round(size_pt * 2))))
    pf = st.paragraph_format
    pf.left_indent = Cm(left_cm)
    pf.first_line_indent = Cm(0.0)
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.2


# ---------------------------------------------------------------------------
# Native OMML Equation Builder
# ---------------------------------------------------------------------------
def _m(tag, *children, **attrs):
    el = etree.Element(f"{{{M_NS}}}{tag}", nsmap={"m": M_NS, "w": W_NS})
    for k, v in attrs.items():
        el.set(f"{{{M_NS}}}{k}", v)
    for ch in children:
        el.append(ch)
    return el


def mr(text, italic=None, bold=False):
    r = _m("r")
    rPr = _m("rPr")
    if italic is False:
        rPr.append(_m("nor"))
    r.append(rPr)
    wrPr = etree.SubElement(r, f"{{{W_NS}}}rPr")
    rf = etree.SubElement(wrPr, f"{{{W_NS}}}rFonts")
    for a in ("ascii", "hAnsi", "cs"):
        rf.set(f"{{{W_NS}}}{a}", "Cambria Math")
    sz = etree.SubElement(wrPr, f"{{{W_NS}}}sz")
    sz.set(f"{{{W_NS}}}val", "25")
    szCs = etree.SubElement(wrPr, f"{{{W_NS}}}szCs")
    szCs.set(f"{{{W_NS}}}val", "25")
    if bold:
        etree.SubElement(wrPr, f"{{{W_NS}}}b")
    t = _m("t")
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    r.append(t)
    return r


def me(*items):
    e = _m("e")
    for it in items:
        e.append(it)
    return e


def msub(base, sub):
    return _m("sSub", me(*(base if isinstance(base, list) else [base])),
              _m("sub", *(sub if isinstance(sub, list) else [sub])))


def msup(base, sup):
    return _m("sSup", me(*(base if isinstance(base, list) else [base])),
              _m("sup", *(sup if isinstance(sup, list) else [sup])))


def mfrac(num, den):
    return _m("f",
              _m("num", *(num if isinstance(num, list) else [num])),
              _m("den", *(den if isinstance(den, list) else [den])))


def mdelim(expr, beg="(", end=")"):
    dPr = _m("dPr")
    b = _m("begChr"); b.set(f"{{{M_NS}}}val", beg); dPr.append(b)
    e = _m("endChr"); e.set(f"{{{M_NS}}}val", end); dPr.append(e)
    return _m("d", dPr, me(*(expr if isinstance(expr, list) else [expr])))


def mrad(expr, deg=None):
    radPr = _m("radPr")
    if deg is None:
        dh = _m("degHide")
        dh.set(f"{{{M_NS}}}val", "1")
        radPr.append(dh)
        return _m("rad", radPr, _m("deg"), me(*(expr if isinstance(expr, list) else [expr])))
    return _m("rad", radPr, _m("deg", *(deg if isinstance(deg, list) else [deg])),
              me(*(expr if isinstance(expr, list) else [expr])))


def mnary(chr_sym, sub, sup, expr):
    nPr = _m("naryPr")
    ch = _m("chr")
    ch.set(f"{{{M_NS}}}val", chr_sym)
    nPr.append(ch)
    loc = _m("limLoc")
    loc.set(f"{{{M_NS}}}val", "undOvr")
    nPr.append(loc)
    if sup is None:
        sh = _m("supHide")
        sh.set(f"{{{M_NS}}}val", "1")
        nPr.append(sh)
    return _m("nary", nPr,
              _m("sub", *(sub if isinstance(sub, list) else [sub])),
              _m("sup", *(sup if isinstance(sup, list) else [sup])) if sup is not None else _m("sup"),
              me(*(expr if isinstance(expr, list) else [expr])))


def mbar(expr):
    accPr = _m("accPr")
    ch = _m("chr")
    ch.set(f"{{{M_NS}}}val", "\u0304")
    accPr.append(ch)
    return _m("acc", accPr, me(*(expr if isinstance(expr, list) else [expr])))


def add_omml_equation(doc, omml_nodes, eq_num_label):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(tbl)
    set_table_fixed_widths(tbl, [13.5, 2.0])
    row = tbl.rows[0]
    set_row_cant_split(row)

    c0, c1 = row.cells[0], row.cells[1]
    c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    set_cell_margins(c0, top=55, bottom=55, left=20, right=20)
    set_cell_margins(c1, top=55, bottom=55, left=0, right=20)

    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.first_line_indent = Cm(0)
    p0.paragraph_format.space_before = Pt(2)
    p0.paragraph_format.space_after = Pt(2)
    p0.paragraph_format.line_spacing = 1.15
    p0._p.append(_m("oMathPara", _m("oMath", *omml_nodes)))

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.first_line_indent = Cm(0)
    p1.paragraph_format.space_before = Pt(2)
    p1.paragraph_format.space_after = Pt(2)
    p1.paragraph_format.line_spacing = 1.15
    r1 = p1.add_run(eq_num_label)
    set_run_font(r1, size_pt=12.5, color=TEXT_CLR)

    sp = doc.add_paragraph()
    sp.paragraph_format.first_line_indent = Cm(0)
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.line_spacing = 1.0
    return tbl


# ---------------------------------------------------------------------------
# Inline Markup Parser (*italic*, _{sub}, ^{sup}) — NO BOLD allowed in body!
# ---------------------------------------------------------------------------
CITED_NUMS = set()
INLINE_PATTERN = re.compile(r"(\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})")


def add_rich_text(paragraph, text, size_pt=13, base_bold=False, base_italic=False, color=TEXT_CLR, allow_citations=True):
    assert "**" not in text, f"Bold markup '**' is forbidden in body/text: {text[:80]}"
    if allow_citations:
        for m in re.finditer(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]", text):
            chunk = m.group(1)
            for part in re.split(r"\s*,\s*", chunk):
                if "–" in part or "-" in part:
                    a, b = re.split(r"\s*[–-]\s*", part)
                    for k in range(int(a), int(b) + 1):
                        CITED_NUMS.add(k)
                else:
                    CITED_NUMS.add(int(part))

    for tok in INLINE_PATTERN.split(text):
        if not tok:
            continue
        if tok.startswith("*") and tok.endswith("*"):
            r = paragraph.add_run(tok[1:-1])
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=True, color=color)
        elif tok.startswith("_{") and tok.endswith("}"):
            r = paragraph.add_run(tok[2:-1])
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic, color=color)
            r.font.subscript = True
        elif tok.startswith("^{") and tok.endswith("}"):
            r = paragraph.add_run(tok[2:-1])
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic, color=color)
            r.font.superscript = True
        else:
            r = paragraph.add_run(tok)
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic, color=color)


# ---------------------------------------------------------------------------
# High-level Content Builders
# ---------------------------------------------------------------------------
def add_body_p(doc, text, first_indent_cm=1.0, space_after=6):
    p = doc.add_paragraph(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(first_indent_cm)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.5
    add_rich_text(p, text, size_pt=13, base_bold=False)
    return p


def add_h1(doc, text, page_break_before=True, style_name="Heading 1", bottom_rule=False):
    p = doc.add_paragraph(style=style_name)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.page_break_before = page_break_before
    r = p.add_run(text)
    set_run_font(r, size_pt=15, bold=True, color=BLACK)
    if bottom_rule:
        set_paragraph_bottom_border(p, color=BLACK_HEX, sz="8", space="5")
    return p


def add_h2(doc, text):
    p = doc.add_paragraph(style="Heading 2")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=14, bold=True, color=BLACK)
    return p


def add_h3(doc, text):
    p = doc.add_paragraph(style="Heading 3")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=13, bold=True, color=TEXT_CLR)
    return p


def add_figure(doc, filename, label, caption_text, width_cm=15.0):
    img_path = os.path.join(FIG_DIR, filename)
    assert os.path.exists(img_path), f"Missing figure: {img_path}"
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Cm(0)
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.line_spacing = 1.0
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(img_path, width=Cm(width_cm))

    p_cap = doc.add_paragraph(style="FigureCaption")
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.first_line_indent = Cm(0)
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(10)
    p_cap.paragraph_format.line_spacing = 1.25
    rl = p_cap.add_run(f"{label}: ")
    set_run_font(rl, size_pt=12, bold=True, italic=True, color=BLACK)
    add_rich_text(p_cap, caption_text, size_pt=12, base_italic=True, color=TEXT_CLR, allow_citations=False)


def add_styled_table(doc, headers, rows, col_widths_cm, alignments=None, caption_label=None,
                     caption_text=None, font_size=10.5, pad_v=50, grid=False, highlight_rows=None, keep_together=False):
    if caption_label and caption_text:
        p_cap = doc.add_paragraph(style="TableCaption")
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.first_line_indent = Cm(0)
        p_cap.paragraph_format.space_before = Pt(8)
        p_cap.paragraph_format.space_after = Pt(4)
        p_cap.paragraph_format.line_spacing = 1.25
        p_cap.paragraph_format.keep_with_next = True
        rl = p_cap.add_run(f"{caption_label}: ")
        set_run_font(rl, size_pt=12, bold=True, italic=True, color=BLACK)
        add_rich_text(p_cap, caption_text, size_pt=12, base_italic=True, color=TEXT_CLR, allow_citations=False)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    if grid:
        set_table_grid_borders(tbl)
    else:
        set_table_borders(tbl)
    set_table_fixed_widths(tbl, col_widths_cm)

    if alignments is None:
        alignments = [WD_ALIGN_PARAGRAPH.LEFT] * len(headers)
    highlight_rows = set(highlight_rows or [])

    hrow = tbl.rows[0]
    set_row_header(hrow)
    set_row_cant_split(hrow)
    for j, htxt in enumerate(headers):
        cell = hrow.cells[j]
        set_cell_shading(cell, HDR_BG_HEX)
        set_cell_margins(cell, top=68, bottom=68, left=65, right=65)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.12
        if keep_together:
            p.paragraph_format.keep_with_next = True
        add_rich_text(p, htxt, size_pt=font_size, base_bold=True, color=BLACK, allow_citations=False)

    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        set_row_cant_split(row)
        is_hl = i in highlight_rows
        bg = "EEF4FB" if is_hl else (ZEBRA_HEX if (i % 2 == 1 and not grid) else "FFFFFF")
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=pad_v, bottom=pad_v, left=65, right=65)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = alignments[j]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.14
            if keep_together and i < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
            add_rich_text(p, val, size_pt=font_size, base_bold=False, color=TEXT_CLR, allow_citations=True)

    sp = doc.add_paragraph()
    sp.paragraph_format.first_line_indent = Cm(0)
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(5)
    sp.paragraph_format.line_spacing = 1.0
    return tbl


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------


def init_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(13)
    normal.font.color.rgb = TEXT_CLR
    rPr = normal._element.get_or_add_rPr()
    rFonts = OxmlElement("w:rFonts")
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(a), "Times New Roman")
    rPr.insert(0, rFonts)
    szCs = OxmlElement("w:szCs")
    szCs.set(qn("w:val"), "26")
    rPr.append(szCs)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)

    for hname, sz, bold, clr, sb, sa in [
        ("Heading 1", 15, True, BLACK, 0, 12),
        ("Heading 2", 14, True, BLACK, 12, 6),
        ("Heading 3", 13, True, TEXT_CLR, 8, 4),
    ]:
        st = doc.styles[hname]
        st.font.name = "Times New Roman"
        st.font.size = Pt(sz)
        st.font.bold = bold
        st.font.color.rgb = clr
        hrPr = st._element.get_or_add_rPr()
        old_rf = hrPr.find(qn("w:rFonts"))
        if old_rf is not None:
            hrPr.remove(old_rf)
        hrf = OxmlElement("w:rFonts")
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            hrf.set(qn(a), "Times New Roman")
        hrPr.insert(0, hrf)
        st.paragraph_format.space_before = Pt(sb)
        st.paragraph_format.space_after = Pt(sa)
        st.paragraph_format.keep_with_next = True

    toc_h = doc.styles.add_style("TocHeadingCustom", 1)
    toc_h.base_style = doc.styles["Normal"]
    toc_h.font.name = "Times New Roman"
    toc_h.font.size = Pt(15)
    toc_h.font.bold = True
    toc_h.font.color.rgb = BLACK
    toc_h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    toc_h.paragraph_format.keep_with_next = True
    toc_h.paragraph_format.space_before = Pt(0)
    toc_h.paragraph_format.space_after = Pt(12)

    for cname in ("FigureCaption", "TableCaption"):
        cs = doc.styles.add_style(cname, 1)
        cs.base_style = doc.styles["Normal"]
        cs.font.name = "Times New Roman"
        cs.font.size = Pt(12)
        cs.font.italic = True
        cs.font.color.rgb = TEXT_CLR
        cs.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cs.paragraph_format.first_line_indent = Cm(0)
        cs.paragraph_format.line_spacing = 1.25
        cs.paragraph_format.keep_together = True

    set_toc_style_formatting(doc, "TOC 1", 10.5, bold=True, left_cm=0.0, space_before=2.0, space_after=0.5, color=BLACK)
    doc.styles["TOC 1"].paragraph_format.line_spacing = 1.05
    set_toc_style_formatting(doc, "TOC 2", 9.8, bold=False, left_cm=0.5, space_before=0.5, space_after=0.2, color=TEXT_CLR)
    doc.styles["TOC 2"].paragraph_format.line_spacing = 1.04
    set_toc_style_formatting(doc, "TOC 3", 9.2, bold=False, left_cm=1.0, space_before=0.2, space_after=0.2, color=MUTED)
    doc.styles["TOC 3"].paragraph_format.line_spacing = 1.04
    set_toc_style_formatting(doc, "Table of Figures", 9.2, bold=False, left_cm=0.0, space_before=0.4, space_after=0.8, color=TEXT_CLR)
    doc.styles["Table of Figures"].paragraph_format.line_spacing = 1.05
