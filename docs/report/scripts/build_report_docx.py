# -*- coding: utf-8 -*-
"""Dựng báo cáo Word đồ án TTNT từ `docs/report/Bao_cao_DoAn_TTNT.md`.

Bố cục: bìa ngoài (có khung) -> bìa trong -> phần đầu (số trang La Mã: phân công, đánh giá chéo,
mục lục, danh mục hình, danh mục bảng, các mục `#` đứng trước Chương 1) -> thân bài (số trang 1, 2, ...).

Quy ước Markdown mà script hiểu:
    # Chương 1. ...            tiêu đề chương (sang trang mới)
    ## 1.1. ...  /  ### 1.1.1. ...
    Đoạn văn thường             văn xuôi, căn đều, thụt 1 cm. KHÔNG dùng **đậm** (bị chặn như bản SERS).
    *nghiêng*, _{chỉ số dưới}, ^{chỉ số trên}, trích dẫn [1], [2–4]
    ![Hình 2.1: Chú thích](outputs/figures/xxx.png)            hình, đường dẫn tính từ gốc đồ án
    Bảng 2.1: Chú thích        dòng ngay trước một bảng | a | b | -> bảng có chú thích
    {{csv outputs/tables/x.csv | cols=a,b | headers=A,B | caption=Bảng 4.1: ... | digits=4 | rows=10}}
    $$ F1 = 2PR / (P + R) $$  (2.1)                             công thức đặt giữa, có số
    - gạch đầu dòng            được phép nhưng nên hạn chế trong thân bài (in cảnh báo)
    <!-- VIẾT: ... -->         chỗ chưa viết: hiện chữ đỏ [CHƯA VIẾT] trong Word để dễ rà soát

Chạy (cần python-docx):
    python docs/report/scripts/build_report_docx.py
    python docs/report/scripts/build_report_docx.py --strict   # lỗi nếu còn chỗ CHƯA VIẾT
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_khung import (  # noqa: E402
    BLACK,
    BLACK_HEX,
    CITED_NUMS,
    MUTED,
    RED_TITLE,
    TEXT_CLR,
    WD_ALIGN_PARAGRAPH,
    WD_SECTION,
    WD_TABLE_ALIGNMENT,
    Cm,
    Document,
    Pt,
    RGBColor,
    add_body_p,
    add_cover_page_border,
    add_figure,
    add_h1,
    add_h2,
    add_h3,
    add_rich_text,
    add_styled_table,
    add_word_field,
    init_styles,
    remove_page_borders,
    remove_table_borders,
    set_cell_margins,
    set_row_cant_split,
    set_run_font,
    set_section_margins,
    set_section_pg_num,
    set_table_fixed_widths,
    set_update_fields_on_open,
)

PROJECT = Path(__file__).resolve().parents[3]
MD_PATH = PROJECT / "docs" / "report" / "Bao_cao_DoAn_TTNT.md"
OUT_DOCX = PROJECT / "docs" / "report" / "Bao_cao_DoAn_TTNT.docx"
CONTENT_W = 15.5

# ---------------------------------------------------------------------------
# Thông tin bìa và phân công: lấy đúng theo bản đã nộp (Yeucaugiaovien/BaoCaophancong (1).docx)
# ---------------------------------------------------------------------------
COVER = {
    "uni": "ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH",
    "school": "TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN",
    "faculty": "KHOA VẬT LÝ – VẬT LÝ KỸ THUẬT",
    "kind": "BÁO CÁO ĐỒ ÁN MÔN HỌC",
    "course": "TRÍ TUỆ NHÂN TẠO – PET10117",
    "title": "NHẬN DIỆN VÀ PHÂN LOẠI BỆNH CÂY LÚA MÌ\nỨNG DỤNG TIỀN XỬ LÝ SAM KẾT HỢP\nYOLO-CLS VÀ MẠNG CNN",
    "advisor": "TS. Bùi Đức Thanh",
    "group": "Nhóm thứ nhất",
    "place_date": "TP. HỒ CHÍ MINH – 12/2026",
    "semester": "Học kỳ 1, Năm học 2026–2027",
}
MEMBERS = [
    ("Lê Minh Đoàn", "23130105", "Trưởng nhóm, đánh giá mô hình và hoàn thiện báo cáo",
     "Lập kế hoạch, phân công và theo dõi tiến độ; tổng hợp kết quả hai mô hình, đánh giá trên tập kiểm tra "
     "bằng Accuracy, Precision, Recall, F1-Score; so sánh ảnh gốc và ảnh qua SAM; viết phần Giới thiệu, "
     "Đánh giá, Kết luận; kiểm tra chéo số liệu, tổng hợp slide và báo cáo."),
    ("Cù Khắc Thiên Bảo", "23130005", "Xử lý dữ liệu và tích hợp tiền xử lý SAM",
     "Khám phá dữ liệu (EDA), làm sạch ảnh lỗi và trùng lặp, chuẩn hóa kích thước, tăng cường dữ liệu; "
     "phân tích không giám sát (PCA, t-SNE/UMAP, K-Means); tích hợp SAM tách nền; chia cố định "
     "Train/Validation/Test 70/15/15 bàn giao cho Thành viên 3 và 4."),
    ("Lê Đức Tuấn", "23130060", "Phát triển và tối ưu mô hình 1 (YOLO-cls)",
     "Huấn luyện YOLO-cls trên ảnh gốc và ảnh tách nền SAM; tối ưu siêu tham số (learning rate, batch size, "
     "optimizer, số epoch, scheduler, regularization); ghi log, xuất biểu đồ loss/accuracy và trọng số tốt nhất."),
    ("Nguyễn Tấn Nghĩa", "23130173", "Phát triển mô hình 2 (CNN đối chứng) và xây dựng Demo",
     "Huấn luyện và tối ưu EfficientNet-B0 bằng Transfer Learning và Fine-tuning hai pha; so sánh cấu hình "
     "trước và sau tinh chỉnh; đóng gói mô hình tốt nhất thành ứng dụng Demo Gradio."),
]

PLACEHOLDER_RE = re.compile(r"<!--\s*(.*?)\s*-->", re.S)
FIG_RE = re.compile(r"^!\[(Hình\s+[\d.]+):\s*(.*?)\]\((.+?)\)\s*$")
CAP_RE = re.compile(r"^(Bảng\s+[\d.A-Za-z]+):\s*(.+)$")
CSV_RE = re.compile(r"^\{\{csv\s+(.+?)\}\}\s*$")
EQ_RE = re.compile(r"^\$\$(.+?)\$\$\s*(\(([\d.]+)\))?\s*$")
CITE_TOKEN_RE = re.compile(r"(\[\d+(?:\s*[,–-]\s*\d+)*\])")
REF_ITEM_RE = re.compile(r"^\[(\d+)\]\s*(.+)$")
TODO_COUNT = 0
WARNINGS: list[str] = []


# ---------------------------------------------------------------------------
# Numbered References ([1], [2], ...) & Clickable Cross-References (REF \r \h)
# ---------------------------------------------------------------------------
def _register_ieee_ref_numbering(doc) -> int:
    """Đăng ký kiểu đánh số [1], [2], ... trong word/numbering.xml đúng thứ tự schema OOXML."""
    num_el = doc.part.numbering_part._element
    w_tag = qn("w:abstractNum")
    w_num_tag = qn("w:num")

    existing_abs = [int(el.get(qn("w:abstractNumId"))) for el in num_el.findall(w_tag)]
    existing_nums = [int(el.get(qn("w:numId"))) for el in num_el.findall(w_num_tag)]
    new_abs_id = max(existing_abs, default=-1) + 1
    new_num_id = max(existing_nums, default=0) + 1

    abs_xml = parse_xml(
        f'<w:abstractNum {nsdecls("w")} w:abstractNumId="{new_abs_id}">'
        f'  <w:multiLevelType w:val="singleLevel"/>'
        f'  <w:lvl w:ilvl="0">'
        f'    <w:start w:val="1"/>'
        f'    <w:numFmt w:val="decimal"/>'
        f'    <w:lvlText w:val="[%1]"/>'
        f'    <w:lvlJc w:val="left"/>'
        f'    <w:pPr><w:ind w:left="680" w:hanging="680"/></w:pPr>'
        f'    <w:rPr>'
        f'      <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'
        f'      <w:color w:val="{BLACK_HEX}"/>'
        f'      <w:sz w:val="26"/><w:szCs w:val="26"/>'
        f'    </w:rPr>'
        f'  </w:lvl>'
        f'</w:abstractNum>'
    )
    first_num = num_el.find(w_num_tag)
    if first_num is not None:
        num_el.insert(list(num_el).index(first_num), abs_xml)
    else:
        num_el.append(abs_xml)

    num_xml = parse_xml(
        f'<w:num {nsdecls("w")} w:numId="{new_num_id}">'
        f'  <w:abstractNumId w:val="{new_abs_id}"/>'
        f'</w:num>'
    )
    num_el.append(num_xml)
    return new_num_id


def _add_text_with_xref_citations(paragraph, text: str, size_pt: float = 13, color=TEXT_CLR) -> None:
    """Chèn văn bản giàu định dạng và biến mọi trích dẫn [n] thành Cross-Reference bấm nhảy được."""
    assert "**" not in text, f"Bold markup '**' is forbidden in body/text: {text[:80]}"
    for tok in CITE_TOKEN_RE.split(text):
        if not tok:
            continue
        if CITE_TOKEN_RE.fullmatch(tok):
            inner = tok[1:-1]
            parts = re.split(r"\s*,\s*", inner)
            for idx, part in enumerate(parts):
                if idx > 0:
                    sep = paragraph.add_run(", ")
                    set_run_font(sep, size_pt=size_pt, color=color)
                if "–" in part or "-" in part:
                    a_str, b_str = re.split(r"\s*[–-]\s*", part)
                    a_num, b_num = int(a_str), int(b_str)
                    for k in range(a_num, b_num + 1):
                        CITED_NUMS.add(k)
                    add_word_field(
                        paragraph, f"REF _Ref_TLTK_{a_num} \\r \\h",
                        font_size=size_pt, color=color, placeholder=f"[{a_num}]",
                    )
                    dash = paragraph.add_run("–")
                    set_run_font(dash, size_pt=size_pt, color=color)
                    add_word_field(
                        paragraph, f"REF _Ref_TLTK_{b_num} \\r \\h",
                        font_size=size_pt, color=color, placeholder=f"[{b_num}]",
                    )
                else:
                    n = int(part)
                    CITED_NUMS.add(n)
                    add_word_field(
                        paragraph, f"REF _Ref_TLTK_{n} \\r \\h",
                        font_size=size_pt, color=color, placeholder=f"[{n}]",
                    )
        else:
            add_rich_text(paragraph, tok, size_pt=size_pt, base_bold=False, color=color, allow_citations=False)


def _add_body_p_xref(doc, text: str, first_indent_cm: float = 1.0, space_after: float = 6):
    p = doc.add_paragraph(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(first_indent_cm)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.5
    _add_text_with_xref_citations(p, text, size_pt=13, color=TEXT_CLR)
    return p


def _add_reference_item(doc, ref_num: int, ref_body: str, num_id: int) -> None:
    """Tạo một mục Tài liệu tham khảo đánh số tự động [%1] kèm bookmark _Ref_TLTK_n."""
    p = doc.add_paragraph(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.5

    pPr = p._p.get_or_add_pPr()
    numPr = parse_xml(
        f'<w:numPr {nsdecls("w")}>'
        f'  <w:ilvl w:val="0"/>'
        f'  <w:numId w:val="{num_id}"/>'
        f'</w:numPr>'
    )
    pPr.append(numPr)

    bm_id = str(5000 + ref_num)
    bm_start = OxmlElement("w:bookmarkStart")
    bm_start.set(qn("w:id"), bm_id)
    bm_start.set(qn("w:name"), f"_Ref_TLTK_{ref_num}")
    p._p.append(bm_start)

    add_rich_text(p, ref_body, size_pt=13, allow_citations=False)

    bm_end = OxmlElement("w:bookmarkEnd")
    bm_end.set(qn("w:id"), bm_id)
    p._p.append(bm_end)


# ---------------------------------------------------------------------------
# Bìa
# ---------------------------------------------------------------------------
def _c_para(doc, text, sz=13, bold=False, italic=False, underline=False, align=WD_ALIGN_PARAGRAPH.CENTER,
            left_cm=0.0, color=BLACK, sb=0, sa=0, ls=1.25):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.left_indent = Cm(left_cm)
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(sb)
    p.paragraph_format.space_after = Pt(sa)
    p.paragraph_format.line_spacing = ls
    r = p.add_run(text)
    set_run_font(r, size_pt=sz, bold=bold, italic=italic, color=color)
    if underline:
        r.underline = True
    return p


def _cover(doc, inner: bool):
    c = COVER
    _c_para(doc, c["uni"], sz=13, sb=10, sa=2)
    _c_para(doc, c["school"], sz=13.5, sa=2)
    _c_para(doc, c["faculty"], sz=13.5, bold=True, sa=4)
    _c_para(doc, "--------------------------------", sz=12, sa=30)
    _c_para(doc, c["kind"], sz=20, bold=True, sb=6, sa=24)
    _c_para(doc, "Môn học:", sz=13, bold=True, italic=True, underline=True, align=WD_ALIGN_PARAGRAPH.LEFT, left_cm=0.6, sa=8)
    _c_para(doc, c["course"], sz=15.5, bold=True, sa=2 if inner else 24)
    if inner:
        _c_para(doc, c["semester"], sz=11.5, italic=True, color=MUTED, sa=20)
    _c_para(doc, "Đề tài:", sz=13, bold=True, italic=True, underline=True, align=WD_ALIGN_PARAGRAPH.LEFT, left_cm=0.6, sa=8)
    _c_para(doc, c["title"], sz=14, bold=True, color=RED_TITLE, sa=32, ls=1.38)

    rows = [("GV HƯỚNG DẪN:", c["advisor"], True), ("NHÓM THỰC HIỆN:", c["group"], True)]
    for i, (name, mssv, *_rest) in enumerate(MEMBERS):
        rows.append(("THÀNH VIÊN:" if i == 0 else "", f"{i + 1}. {name}".ljust(26) + f"MSSV: {mssv}", False))
    info = doc.add_table(rows=len(rows), cols=2)
    info.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(info)
    set_table_fixed_widths(info, [5.6, 9.2])
    for i, (k, v, vb) in enumerate(rows):
        row = info.rows[i]
        set_row_cant_split(row)
        for j, (txt, bld) in enumerate([(k, True), (v, vb)]):
            cell = row.cells[j]
            set_cell_margins(cell, top=58, bottom=58, left=35, right=35)
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(txt)
            set_run_font(r, size_pt=12.5, bold=bld, color=BLACK)
    _c_para(doc, "", sz=10, sa=48)
    _c_para(doc, "----------------------------------", sz=12, sa=6)
    _c_para(doc, c["place_date"], sz=13, bold=True)


def build_covers(doc):
    s1 = doc.sections[0]
    set_section_margins(s1)
    add_cover_page_border(s1, color=BLACK_HEX, sz="12", space="24")
    _cover(doc, inner=False)
    s2 = doc.add_section(WD_SECTION.NEW_PAGE)
    set_section_margins(s2)
    remove_page_borders(s2)
    s2.header.is_linked_to_previous = False
    s2.footer.is_linked_to_previous = False
    _cover(doc, inner=True)


# ---------------------------------------------------------------------------
# Phần đầu
# ---------------------------------------------------------------------------
def _small_p(doc, text, indent=0.8, size=12):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(indent)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.35
    add_rich_text(p, text, size_pt=size, allow_citations=False)
    return p


def build_front_matter(doc, front_blocks):
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    set_section_margins(sec)
    remove_page_borders(sec)
    sec.header.is_linked_to_previous = False
    sec.footer.is_linked_to_previous = False
    set_section_pg_num(sec, fmt="lowerRoman", start=1)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_word_field(fp, "PAGE", font_size=12, color=TEXT_CLR, placeholder="i")

    add_h1(doc, "BẢNG PHÂN CÔNG NHIỆM VỤ CÁC THÀNH VIÊN", page_break_before=False, style_name="TocHeadingCustom")
    add_styled_table(
        doc,
        headers=["STT", "Họ và tên", "MSSV", "Vai trò", "Công việc và trách nhiệm cụ thể"],
        rows=[[str(i + 1), n, m, r, w] for i, (n, m, r, w) in enumerate(MEMBERS)],
        col_widths_cm=[1.0, 2.9, 2.0, 3.3, 6.3],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER,
                    WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.JUSTIFY],
        font_size=10.5, pad_v=65, grid=True,
    )
    _small_p(doc, "Đánh giá chéo thành viên: sau khi hoàn thành thuyết trình và báo cáo cuối kỳ, từng thành viên "
                  "điền phiếu đánh giá mức độ đóng góp của các thành viên còn lại (dựa trên tiến độ hoàn thành phần "
                  "việc trong bảng trên, chất lượng sản phẩm bàn giao và tinh thần phối hợp) và nộp trực tiếp lên "
                  "hệ thống Moodle theo quy định của giảng viên.")

    for title, field, ph in [
        ("MỤC LỤC", 'TOC \\o "1-3" \\h \\z \\u', "(Cập nhật mục lục tự động bằng Microsoft Word)"),
        ("DANH MỤC CÁC HÌNH VẼ, ĐỒ THỊ", 'TOC \\h \\z \\t "FigureCaption,1"', "(Cập nhật danh mục hình vẽ)"),
        ("DANH MỤC CÁC BẢNG SỐ LIỆU", 'TOC \\h \\z \\t "TableCaption,1"', "(Cập nhật danh mục bảng)"),
    ]:
        add_h1(doc, title, page_break_before=True, style_name="TocHeadingCustom")
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        add_word_field(p, field, font_size=9.5, placeholder=ph)

    for title, blocks in front_blocks:
        add_h1(doc, title.upper(), page_break_before=True, style_name="TocHeadingCustom")
        render_blocks(doc, blocks)


def start_body(doc):
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    set_section_margins(sec)
    remove_page_borders(sec)
    sec.header.is_linked_to_previous = False
    sec.footer.is_linked_to_previous = False
    set_section_pg_num(sec, fmt="decimal", start=1)
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = hp.add_run("Đồ án Trí tuệ nhân tạo – Nhận diện bệnh cây lúa mì")
    set_run_font(r, size_pt=10, italic=True, color=MUTED)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_word_field(fp, "PAGE", font_size=12, color=TEXT_CLR, placeholder="1")


# ---------------------------------------------------------------------------
# Markdown -> khối
# ---------------------------------------------------------------------------
def parse_md(text: str):
    """Trả về list (title, blocks) cho mỗi mục `#`. Block = (kind, payload)."""
    text = PLACEHOLDER_RE.sub(lambda m: "\n@@TODO " + m.group(1).replace("\n", " ") + "\n", text)
    sections: list[tuple[str, list]] = []
    cur: list | None = None
    lines = text.splitlines()
    i = 0
    para: list[str] = []

    def flush():
        if para and cur is not None:
            cur.append(("p", " ".join(s.strip() for s in para)))
        para.clear()

    while i < len(lines):
        ln = lines[i].rstrip()
        s = ln.strip()
        if s.startswith("# "):
            flush()
            cur = []
            sections.append((s[2:].strip(), cur))
        elif cur is None:
            pass  # bỏ phần trước tiêu đề đầu tiên (ghi chú cho người viết)
        elif not s:
            flush()
        elif s.startswith("### "):
            flush(); cur.append(("h3", s[4:].strip()))
        elif s.startswith("## "):
            flush(); cur.append(("h2", s[3:].strip()))
        elif s.startswith("@@TODO"):
            flush(); cur.append(("todo", s[6:].strip()))
        elif FIG_RE.match(s):
            flush(); cur.append(("fig", FIG_RE.match(s).groups()))
        elif CSV_RE.match(s):
            flush(); cur.append(("csv", CSV_RE.match(s).group(1)))
        elif EQ_RE.match(s):
            flush(); m = EQ_RE.match(s); cur.append(("eq", (m.group(1).strip(), m.group(3))))
        elif s.startswith("|") or (CAP_RE.match(s) and i + 1 < len(lines) and lines[i + 1].strip().startswith("|")):
            flush()
            cap = None
            if not s.startswith("|"):
                cap = CAP_RE.match(s).groups()
                i += 1
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            cur.append(("table", (cap, rows)))
            continue
        elif re.match(r"^[-*+]\s+", s):
            flush(); cur.append(("li", re.sub(r"^[-*+]\s+", "", s)))
        else:
            para.append(s)
        i += 1
    flush()
    return sections


def _col_widths(rows):
    n = len(rows[0])
    lens = [max(len(r[j]) if j < len(r) else 0 for r in rows) for j in range(n)]
    lens = [min(max(L, 7), 60) for L in lens]
    tot = sum(lens)
    return [round(CONTENT_W * L / tot, 2) for L in lens]


def _is_num(s: str) -> bool:
    return bool(re.fullmatch(r"[-+]?[\d.,]+%?", s.strip()))


def _table(doc, cap, rows):
    head, body = rows[0], rows[1:]
    aligns = [WD_ALIGN_PARAGRAPH.CENTER if body and all(_is_num(r[j]) for r in body if j < len(r)) else WD_ALIGN_PARAGRAPH.LEFT
              for j in range(len(head))]
    body = [r + [""] * (len(head) - len(r)) for r in body]
    add_styled_table(doc, headers=head, rows=body, col_widths_cm=_col_widths(rows), alignments=aligns,
                     caption_label=cap[0] if cap else None, caption_text=cap[1] if cap else None,
                     font_size=10.5 if len(head) <= 5 else 9.5, pad_v=50)


def _csv_table(doc, spec: str):
    parts = [p.strip() for p in spec.split("|")]
    path = PROJECT / parts[0]
    opts = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
    if not path.exists():
        _todo(doc, f"thiếu {parts[0]} (chạy pipeline để sinh bảng này)")
        return
    with path.open(encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f))
    cols = [c.strip() for c in opts.get("cols", ",".join(data[0].keys())).split(",")]
    heads = [h.strip() for h in opts.get("headers", ",".join(cols)).split(",")]
    digits = int(opts.get("digits", 4))
    if "rows" in opts:
        data = data[: int(opts["rows"])]

    def fmt(v):
        try:
            x = float(v)
            return (f"{x:.{digits}f}" if not x.is_integer() or "." in v else str(int(x))).replace(".", ",")
        except (TypeError, ValueError):
            return v
    rows = [heads] + [[fmt(r.get(c, "")) for c in cols] for r in data]
    cap = CAP_RE.match(opts["caption"]).groups() if "caption" in opts and CAP_RE.match(opts["caption"]) else None
    _table(doc, cap, rows)


def _todo(doc, text):
    global TODO_COUNT
    TODO_COUNT += 1
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(f"[CHƯA VIẾT: {text}]")
    set_run_font(r, size_pt=12, italic=True, color=RGBColor(0xC0, 0x00, 0x00))


def render_blocks(doc, blocks, is_refs: bool = False, ref_num_id: int | None = None):
    for kind, val in blocks:
        if kind == "p":
            m_ref = REF_ITEM_RE.match(val) if (is_refs and ref_num_id is not None) else None
            if m_ref:
                _add_reference_item(doc, int(m_ref.group(1)), m_ref.group(2).strip(), ref_num_id)
            else:
                _add_body_p_xref(doc, val)
        elif kind == "h2":
            add_h2(doc, val)
        elif kind == "h3":
            add_h3(doc, val)
        elif kind == "todo":
            _todo(doc, val.removeprefix("VIẾT:").strip())
        elif kind == "fig":
            label, cap, rel = val
            path = PROJECT / rel
            if path.exists():
                add_figure(doc, str(path), label, cap, width_cm=15.0)
            else:
                _todo(doc, f"{label} thiếu file {rel}")
        elif kind == "table":
            _table(doc, *val)
        elif kind == "csv":
            _csv_table(doc, val)
        elif kind == "eq":
            expr, num = val
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            add_rich_text(p, expr + (f"        ({num})" if num else ""), size_pt=13, base_italic=True, allow_citations=False)
        elif kind == "li":
            WARNINGS.append(f"gạch đầu dòng: {val[:50]}")
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-0.5)
            p.paragraph_format.line_spacing = 1.5
            _add_text_with_xref_citations(p, "– " + val, size_pt=13)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=str(MD_PATH))
    ap.add_argument("--out", default=str(OUT_DOCX))
    ap.add_argument("--strict", action="store_true", help="Báo lỗi nếu còn chỗ CHƯA VIẾT hoặc trích dẫn lệch.")
    a = ap.parse_args()

    sections = parse_md(Path(a.md).read_text(encoding="utf-8"))
    first_body = next((k for k, (t, _) in enumerate(sections) if t.lower().startswith("chương")), len(sections))
    front, body = sections[:first_body], sections[first_body:]

    doc = Document()
    init_styles(doc)
    ref_num_id = _register_ieee_ref_numbering(doc)
    set_update_fields_on_open(doc)
    doc.core_properties.title = "Báo cáo đồ án Trí tuệ nhân tạo: Nhận diện và phân loại bệnh cây lúa mì"
    doc.core_properties.author = "Nhóm thứ nhất (Đoàn, Bảo, Tuấn, Nghĩa)"

    build_covers(doc)
    build_front_matter(doc, front)
    start_body(doc)
    refs_cited: set[int] = set()
    for k, (title, blocks) in enumerate(body):
        is_refs = title.upper().startswith("TÀI LIỆU THAM KHẢO")
        add_h1(doc, title.upper() if not title.lower().startswith("chương") else title, page_break_before=k > 0)
        render_blocks(doc, blocks, is_refs=is_refs, ref_num_id=ref_num_id)
        if is_refs:
            for kind, v in blocks:
                m = REF_ITEM_RE.match(v) if kind == "p" else None
                if m:
                    refs_cited.add(int(m.group(1)))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    doc.save(a.out)
    print(f"Đã lưu: {a.out}")
    missing = sorted(CITED_NUMS - refs_cited) if refs_cited else sorted(CITED_NUMS)
    print(f"Chỗ CHƯA VIẾT: {TODO_COUNT} | gạch đầu dòng: {len(WARNINGS)} | trích dẫn thiếu trong TLTK: {missing}")
    if a.strict and (TODO_COUNT or missing):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
