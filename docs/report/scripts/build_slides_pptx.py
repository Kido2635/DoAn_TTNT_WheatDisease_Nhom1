# -*- coding: utf-8 -*-
"""Tạo bộ slide thuyết trình 15 trang (.pptx) kết hợp phong cách & bảng màu của 2 template người dùng:
- Template 1 (Savvy Finance): nền trắng sáng, dải xanh dương dọc bên trái, thẻ KPI 2 tầng,
  thẻ số thứ tự Key Findings (01..04), vòng tròn xanh mờ trang bìa & cảm ơn.
- Template 2 (Thesis Defense): xanh navy đậm #0F2B5B, 3 pill badge trên đầu + 2 pill badge dưới chân,
  lưới chấm góc nhẹ, khung kết luận nền navy đậm tương phản.

Chạy từ thư mục gốc dự án:
    python docs/report/scripts/build_slides_pptx.py
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT = Path(__file__).resolve().parents[3]
FIG = PROJECT / "outputs" / "figures"
OUT_PPTX = PROJECT / "Nop_Bai_DoAn_TTNT" / "02_Slide_Thuyet_Trinh" / "Slide_Bao_Cao_DoAn_TTNT_Nhom1.pptx"

# Palette blended from Template 1 & Template 2
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
NAVY = RGBColor(0x0F, 0x2B, 0x5B)        # Template 2 primary dark navy
NAVY_SOFT = RGBColor(0x1E, 0x3A, 0x6E)
SLATE = RGBColor(0x1E, 0x29, 0x3B)       # Crisp body text
MUTED = RGBColor(0x47, 0x55, 0x69)
BLUE = RGBColor(0x4E, 0x87, 0xD9)        # Template 2 pill blue
SKY = RGBColor(0x5A, 0x9B, 0xF6)         # Template 1 vibrant blue
SKY_MID = RGBColor(0x94, 0xBE, 0xFB)
SKY_LIGHT = RGBColor(0xBF, 0xD8, 0xFE)
TINT_BG = RGBColor(0xEF, 0xF5, 0xFD)     # Template 1 soft card top
TINT_CARD = RGBColor(0xDC, 0xEA, 0xFD)
BORDER_BLUE = RGBColor(0xC5, 0xDA, 0xF7)
EMERALD = RGBColor(0x0F, 0x76, 0x6E)     # Champion / positive gain
EMERALD_BG = RGBColor(0xE6, 0xF7, 0xF4)
RUST = RGBColor(0xC2, 0x41, 0x0C)        # Warning / SAM drop / leakage
RUST_BG = RGBColor(0xFF, 0xF1, 0xEB)
TABLE_ALT = RGBColor(0xF8, 0xFA, 0xFC)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)

FONT = "Segoe UI"
SW = 13.333
SH = 7.5
TOTAL_SLIDES = 15


def _no_line(shape):
    shape.line.fill.background()


def _set_slide_bg(slide, color=WHITE):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(slide, x, y, w, h, fill_color, border_color=None, border_pt=0.75, rounded=False, adj=0.06):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(st, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if rounded and len(sh.adjustments) > 0:
        sh.adjustments[0] = adj
    if border_color is not None:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(border_pt)
    else:
        _no_line(sh)
    return sh


def _add_oval(slide, x, y, w, h, fill_color=None, border_color=None, border_pt=1.5):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill_color is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_color
    else:
        sh.fill.background()
    if border_color is not None:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(border_pt)
    else:
        _no_line(sh)
    return sh


def _add_donut(slide, x, y, size, fill_color, thickness=0.22):
    sh = slide.shapes.add_shape(MSO_SHAPE.DONUT, Inches(x), Inches(y), Inches(size), Inches(size))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    sh.adjustments[0] = thickness
    _no_line(sh)
    return sh


def _no_shadow(shape):
    shape.shadow.inherit = False


def _add_dot_grid(slide, x0, y0, cols=5, rows=4, step=0.19, r=0.045, color=SKY_LIGHT):
    for r_i in range(rows):
        for c_i in range(cols):
            dot = _add_oval(slide, x0 + c_i * step, y0 + r_i * step, r, r, fill_color=color)
            _no_shadow(dot)


def _add_left_accent_bar(slide, width=0.22):
    # Faux vertical gradient from Template 1 (top vibrant blue -> bottom soft sky)
    bands = [
        RGBColor(0x5A, 0x9B, 0xF6),
        RGBColor(0x74, 0xAC, 0xF8),
        RGBColor(0x90, 0xBE, 0xFA),
        RGBColor(0xAD, 0xD0, 0xFC),
        RGBColor(0xCB, 0xE2, 0xFD),
        RGBColor(0xE8, 0xF1, 0xFE),
    ]
    bh = SH / len(bands)
    for i, clr in enumerate(bands):
        _add_rect(slide, 0, i * bh, width, bh + 0.01, clr)


def _add_text(slide, x, y, w, h, text, size=13, bold=False, italic=False, color=SLATE,
              align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.18, margin=(0.04, 0.04, 0.02, 0.02)):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin[0])
    tf.margin_right = Inches(margin[1])
    tf.margin_top = Inches(margin[2])
    tf.margin_bottom = Inches(margin[3])
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def _add_bullets(slide, x, y, w, h, items, size=12.5, color=SLATE, space_after=5, line_spacing=1.18,
                 bullet_char="• ", bold_prefix_color=NAVY):
    """items: list of str or (bold_prefix, rest_text)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        rb = p.add_run()
        rb.text = bullet_char
        rb.font.name = FONT
        rb.font.size = Pt(size)
        rb.font.bold = True
        rb.font.color.rgb = BLUE
        if isinstance(item, tuple):
            prefix, rest = item
            rp = p.add_run()
            rp.text = prefix
            rp.font.name = FONT
            rp.font.size = Pt(size)
            rp.font.bold = True
            rp.font.color.rgb = bold_prefix_color
            rr = p.add_run()
            rr.text = rest
            rr.font.name = FONT
            rr.font.size = Pt(size)
            rr.font.color.rgb = color
        else:
            rr = p.add_run()
            rr.text = item
            rr.font.name = FONT
            rr.font.size = Pt(size)
            rr.font.color.rgb = color
    return tb


def _add_pill(slide, x, y, w, h, text, fill_color=BLUE, text_color=WHITE, size=9.8, bold=True, align=PP_ALIGN.CENTER):
    sh = _add_rect(slide, x, y, w, h, fill_color, rounded=True, adj=0.5)
    tf = sh.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = text_color
    return sh


def _add_picture_fit(slide, img_path: Path, x, y, box_w, box_h, frame_color=BORDER_BLUE, pad=0.04, bg=WHITE):
    """Place image strictly preserving aspect ratio inside (x, y, box_w, box_h)."""
    assert img_path.exists(), f"Missing image: {img_path}"
    with Image.open(img_path) as im:
        iw, ih = im.size
    if frame_color is not None:
        _add_rect(slide, x, y, box_w, box_h, bg, border_color=frame_color, border_pt=1.0, rounded=True, adj=0.025)
    avail_w = box_w - 2 * pad
    avail_h = box_h - 2 * pad
    scale = min(avail_w / iw, avail_h / ih)
    fw = iw * scale
    fh = ih * scale
    ox = x + (box_w - fw) / 2
    oy = y + (box_h - fh) / 2
    slide.shapes.add_picture(str(img_path), Inches(ox), Inches(oy), width=Inches(fw), height=Inches(fh))


def _add_chrome(slide, slide_num: int, speaker: str, section: str, title: str, subtitle: str | None = None):
    """Consistent Template 1 + Template 2 frame for content slides 2..14."""
    _set_slide_bg(slide, WHITE)
    _add_left_accent_bar(slide, width=0.20)
    # Subtle corner dot accents (Template 2 motif, unobtrusive)
    _add_dot_grid(slide, 12.18, 0.72, cols=5, rows=3, step=0.19, r=0.042, color=RGBColor(0xDB, 0xE8, 0xFA))

    # Top 3 pill badges (Template 2)
    _add_pill(slide, 0.48, 0.20, 3.65, 0.34, "Đồ án Trí tuệ nhân tạo – PET10117", fill_color=BLUE, size=9.6)
    _add_pill(slide, 4.78, 0.20, 3.95, 0.34, f"Nhóm 1  •  {speaker}", fill_color=NAVY, size=9.6)
    _add_pill(slide, 9.38, 0.20, 3.48, 0.34, section, fill_color=BLUE, size=9.6)

    # Slide title & optional subtitle
    _add_text(slide, 0.48, 0.68, 11.75, 0.52, title, size=24.5, bold=True, color=NAVY, line_spacing=1.08)
    if subtitle:
        _add_text(slide, 0.48, 1.18, 11.9, 0.30, subtitle, size=11.5, italic=True, color=MUTED)
        _add_rect(slide, 0.48, 1.50, 12.38, 0.022, SKY_LIGHT)
    else:
        _add_rect(slide, 0.48, 1.24, 12.38, 0.022, SKY_LIGHT)

    # Bottom 2 pill badges (Template 2)
    _add_pill(slide, 0.48, 7.00, 4.60, 0.32, "ĐH Khoa học Tự nhiên – ĐHQG TP.HCM  |  12/2026",
              fill_color=BLUE, size=9.2, bold=False)
    _add_pill(slide, 11.96, 7.00, 0.90, 0.32, f"{slide_num:02d} / {TOTAL_SLIDES}", fill_color=NAVY, size=9.5)


def _add_kpi_card(slide, x, y, w, h, label, value, sub=None, value_bg=SKY, value_sz=22, label_sz=10.5):
    """Two-tone KPI card inspired by Template 1 Slide 3 & 4."""
    top_h = h * 0.42
    bot_h = h - top_h
    _add_rect(slide, x, y, w, h, value_bg, border_color=BORDER_BLUE, border_pt=0.6, rounded=True, adj=0.10)
    _add_rect(slide, x, y, w, top_h + 0.08, TINT_BG, border_color=BORDER_BLUE, border_pt=0.6, rounded=True, adj=0.14)
    # Clean flat seam cover
    _add_rect(slide, x + 0.015, y + top_h - 0.04, w - 0.03, 0.14, TINT_BG)
    # Small downward pointer triangle
    tri = slide.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Inches(x + w / 2 - 0.13), Inches(y + top_h + 0.02),
                                 Inches(0.26), Inches(0.15))
    tri.rotation = 180.0
    tri.fill.solid()
    tri.fill.fore_color.rgb = TINT_BG
    _no_line(tri)

    _add_text(slide, x + 0.08, y + 0.04, w - 0.16, top_h - 0.02, label,
              size=label_sz, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.08)
    if sub:
        _add_text(slide, x + 0.08, y + top_h + 0.15, w - 0.16, bot_h * 0.54, value,
                  size=value_sz, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.02)
        _add_text(slide, x + 0.08, y + top_h + bot_h * 0.62, w - 0.16, bot_h * 0.34, sub,
                  size=8.8, color=RGBColor(0xEE, 0xF5, 0xFF), align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.TOP, line_spacing=1.06)
    else:
        _add_text(slide, x + 0.08, y + top_h + 0.13, w - 0.16, bot_h - 0.16, value,
                  size=value_sz, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.08)


def _add_info_card(slide, x, y, w, h, title, body_items, header_color=NAVY, bg=WHITE,
                   border_color=BORDER_BLUE, title_sz=12.5, body_sz=11.0, is_bullets=True):
    _add_rect(slide, x, y, w, h, bg, border_color=border_color, border_pt=1.0, rounded=True, adj=0.05)
    _add_rect(slide, x + 0.01, y + 0.01, w - 0.02, 0.38, header_color, rounded=True, adj=0.18)
    _add_rect(slide, x + 0.01, y + 0.24, w - 0.02, 0.16, header_color)
    _add_text(slide, x + 0.14, y + 0.04, w - 0.24, 0.32, title,
              size=title_sz, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE)
    if is_bullets:
        _add_bullets(slide, x + 0.12, y + 0.45, w - 0.24, h - 0.52, body_items,
                     size=body_sz, space_after=3.5, line_spacing=1.15)
    else:
        _add_text(slide, x + 0.14, y + 0.47, w - 0.26, h - 0.55, body_items,
                  size=body_sz, color=SLATE, line_spacing=1.2)


def _add_numbered_card(slide, x, y, w, h, num_str, title, body, bg=TINT_CARD, accent=BLUE, title_color=NAVY):
    """Template 1 Slide 11 Key Findings numbered card."""
    _add_rect(slide, x, y, w, h, bg, border_color=BORDER_BLUE, border_pt=0.8, rounded=True, adj=0.08)
    _add_text(slide, x + 0.08, y + 0.05, 0.88, h - 0.10, num_str,
              size=24, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    _add_rect(slide, x + 0.98, y + 0.18, 0.04, h - 0.36, accent)
    _add_text(slide, x + 1.15, y + 0.12, w - 1.30, 0.34, title,
              size=13.0, bold=True, color=title_color, valign=MSO_ANCHOR.MIDDLE)
    _add_text(slide, x + 1.15, y + 0.46, w - 1.30, h - 0.54, body,
              size=11.0, color=SLATE, valign=MSO_ANCHOR.TOP, line_spacing=1.18)


def _add_table(slide, x, y, w, h, headers, rows, col_widths, highlight_rows=None, font_sz=10.5, header_bg=NAVY):
    highlight_rows = set(highlight_rows or [])
    n_rows = 1 + len(rows)
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    # Header
    for ci, htxt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT
        r.font.size = Pt(font_sz)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Data rows
    for ri, rdata in enumerate(rows):
        is_hl = ri in highlight_rows
        bg = EMERALD_BG if is_hl else (WHITE if ri % 2 == 0 else TABLE_ALT)
        for ci, val in enumerate(rdata):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_sz - 0.3)
            r.font.bold = is_hl
            r.font.color.rgb = EMERALD if is_hl else SLATE
    return tbl


def build_slides():
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1 — BÌA (Template 1 geometric circles + Template 2 navy authority)
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s, WHITE)
    _add_left_accent_bar(s, width=0.28)
    # Geometric decorative circles on right (Template 1 signature motif)
    _add_oval(s, 8.95, 1.35, 5.10, 5.10, fill_color=RGBColor(0xA6, 0xCA, 0xFC))
    _add_oval(s, 9.25, -2.55, 4.70, 4.70, fill_color=None, border_color=SKY, border_pt=2.5)
    _add_donut(s, 8.70, 4.65, 5.20, SKY, thickness=0.23)
    _add_dot_grid(s, 0.72, 6.22, cols=6, rows=3, step=0.19, r=0.05, color=SKY_LIGHT)

    _add_pill(s, 0.72, 0.55, 4.85, 0.38, "BÁO CÁO ĐỒ ÁN MÔN HỌC  •  PET10117", fill_color=BLUE, size=10.5)
    _add_text(s, 0.72, 1.08, 7.6, 0.38, "Trường ĐH Khoa học Tự nhiên – ĐHQG TP.HCM  |  Khoa Vật lý – Vật lý Kỹ thuật",
              size=12.0, bold=True, color=MUTED)
    _add_text(s, 0.72, 1.85, 8.15, 1.95,
              "NHẬN DIỆN VÀ PHÂN LOẠI\nBỆNH CÂY LÚA MÌ",
              size=40, bold=True, color=NAVY, line_spacing=1.10)
    _add_rect(s, 0.72, 3.85, 2.2, 0.08, SKY)
    _add_text(s, 0.72, 4.05, 8.05, 0.72,
              "Ứng dụng tiền xử lý tách nền SAM kết hợp YOLO11s-cls và mạng CNN EfficientNet-B0\n(Hướng A — Tập dữ liệu Wheat Plant Diseases, 15 lớp)",
              size=15.0, color=SLATE, line_spacing=1.28)

    # Presenter info block (Template 1 bottom-left bar accent)
    _add_rect(s, 0.72, 5.02, 0.08, 1.02, SKY)
    _add_text(s, 0.94, 4.98, 7.6, 0.32, "GV hướng dẫn: TS. Bùi Đức Thanh   •   Nhóm 1 (Nhóm thứ nhất)   •   12/2026",
              size=12.5, bold=True, color=NAVY)
    _add_text(s, 0.94, 5.34, 7.7, 0.72,
              "01. Lê Minh Đoàn (23130105)   •   02. Cù Khắc Thiên Bảo (23130005)\n"
              "03. Lê Đức Tuấn (23130060)     •   04. Nguyễn Tấn Nghĩa (23130173)",
              size=12.0, color=SLATE, line_spacing=1.35)

    # =========================================================================
    # SLIDE 2 — ĐẶT VẤN ĐỀ, MỤC TIÊU & PHÂN CÔNG NHÓM [TC1]
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 2, "TV1: Lê Minh Đoàn", "Giới thiệu & Phân công",
                "Đặt vấn đề, Mục tiêu & Phân công nhóm [TC1]",
                "Thời lượng trình bày dự kiến: 14,5 phút  •  Đủ 4 vai trò theo bản phân công đã nộp")

    # Top strip: Problem + 3 Goals
    _add_rect(s, 0.48, 1.66, 12.38, 1.48, TINT_BG, border_color=BORDER_BLUE, border_pt=1.0, rounded=True, adj=0.06)
    _add_rect(s, 0.48, 1.66, 0.14, 1.48, NAVY)
    _add_text(s, 0.80, 1.76, 5.55, 0.32, "Bối cảnh & Đặt vấn đề", size=13.5, bold=True, color=NAVY)
    _add_text(s, 0.80, 2.10, 5.45, 0.92,
              "Bệnh và sâu hại lúa mì (rỉ sắt, phấn trắng, đạo ôn, Fusarium, rệp...) gây giảm năng suất mạnh. "
              "Giám định bằng mắt thường tốn thời gian, phụ thuộc kinh nghiệm và dễ nhầm lẫn ngoài đồng ruộng.",
              size=11.5, color=SLATE, line_spacing=1.22)
    _add_rect(s, 6.45, 1.82, 0.025, 1.15, BORDER_BLUE)
    _add_text(s, 6.72, 1.76, 5.9, 0.32, "3 Mục tiêu chính của đồ án", size=13.5, bold=True, color=NAVY)
    _add_bullets(s, 6.72, 2.08, 5.92, 1.00, [
        ("Dữ liệu & SAM: ", "Làm sạch, chống rò rỉ, chia 70/15/15, tích hợp tách nền MobileSAM."),
        ("Mô hình hóa: ", "Huấn luyện, tinh chỉnh YOLO11s-cls và EfficientNet-B0 (ảnh gốc vs SAM)."),
        ("Đánh giá & Demo: ", "Chấm độc lập trên Test (Macro F1), đóng gói web Demo Gradio."),
    ], size=11.0, space_after=2.5, line_spacing=1.14)

    _add_text(s, 0.48, 3.30, 12.3, 0.32, "Phân công nhiệm vụ 04 thành viên (Bản phân công đã nộp)", size=13.5, bold=True, color=NAVY)
    members = [
        ("TV1 • Lê Minh Đoàn", "23130105", "Trưởng nhóm & Đánh giá",
         "• Lập kế hoạch, theo dõi tiến độ\n• Đánh giá Test (Bảng 4.1)\n• So sánh gốc vs SAM, báo cáo\n• Trình bày: 4,5 phút (Phần 1 & 5)", NAVY),
        ("TV2 • Cù Khắc Thiên Bảo", "23130005", "Dữ liệu & Tiền xử lý SAM",
         "• EDA, lọc trùng MD5/dHash\n• Học không giám sát (PCA, K-Means)\n• Tách nền MobileSAM (GĐ 6)\n• Trình bày: 3,5 phút (Phần 2)", BLUE),
        ("TV3 • Lê Đức Tuấn", "23130060", "Mô hình 1: YOLO-cls",
         "• Huấn luyện YOLO11s-cls\n• Baseline & Tuned (gốc / SAM)\n• Biểu đồ loss/acc & log GĐ 7\n• Trình bày: 3,0 phút (Phần 3)", SKY),
        ("TV4 • Nguyễn Tấn Nghĩa", "23130173", "CNN đối chứng & Demo",
         "• EfficientNet-B0 (2 pha FT)\n• Baseline & Tuned (gốc / SAM)\n• Xây dựng Demo Gradio\n• Trình bày: 3,5 phút (Phần 4)", EMERALD),
    ]
    cw = 2.94
    gap = 0.205
    for i, (name, mssv, role, desc, hdr_clr) in enumerate(members):
        mx = 0.48 + i * (cw + gap)
        _add_rect(s, mx, 3.70, cw, 3.05, WHITE, border_color=BORDER_BLUE, border_pt=1.0, rounded=True, adj=0.05)
        _add_rect(s, mx + 0.01, 3.71, cw - 0.02, 0.86, hdr_clr, rounded=True, adj=0.12)
        _add_rect(s, mx + 0.01, 4.30, cw - 0.02, 0.28, hdr_clr)
        _add_text(s, mx + 0.12, 3.78, cw - 0.24, 0.30, name, size=11.6, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_text(s, mx + 0.12, 4.06, cw - 0.24, 0.24, f"MSSV: {mssv}", size=10.0, color=RGBColor(0xE2, 0xEC, 0xFC), align=PP_ALIGN.CENTER)
        _add_text(s, mx + 0.10, 4.30, cw - 0.20, 0.25, role, size=9.6, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        _add_text(s, mx + 0.14, 4.72, cw - 0.28, 1.88, desc, size=10.7, color=SLATE, line_spacing=1.42)

    # =========================================================================
    # SLIDE 3 — CƠ SỞ CHỌN HƯỚNG A & KIẾN TRÚC TỔNG THỂ
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 3, "TV1: Lê Minh Đoàn", "Kiến trúc hệ thống",
                "Cơ sở lựa chọn Hướng A & Kiến trúc tổng thể",
                "Lý do điều chỉnh từ Detection sang Classification kết hợp tiền xử lý tách nền SAM")

    _add_info_card(s, 0.48, 1.68, 4.18, 1.56, "1. Hạn chế nhãn dữ liệu gốc",
                   [
                       "Tập Wheat Plant Diseases chỉ có nhãn lớp toàn ảnh (image-level).",
                       "Không có bounding box hoặc mask nên R-CNN / YOLO Detection không chạy trực tiếp được.",
                   ], header_color=RUST, bg=RUST_BG, border_color=RGBColor(0xF5, 0xC6, 0xB3), body_sz=10.8)
    _add_info_card(s, 0.48, 3.40, 4.18, 1.58, "2. Vai trò của MobileSAM",
                   [
                       "Phân vùng không gắn nhãn lớp (class-agnostic segmentation).",
                       "Tách vùng lá/bông ở trung tâm làm tiền xử lý đối chứng song song với ảnh gốc.",
                   ], header_color=BLUE, bg=TINT_BG, body_sz=10.8)
    _add_info_card(s, 0.48, 5.14, 4.18, 1.62, "3. Hai họ mô hình đối chứng",
                   [
                       ("YOLO11s-cls: ", "Tốc độ suy luận rất nhanh (5,46M tham số)."),
                       ("EfficientNet-B0: ", "CNN gọn nhẹ chuẩn học thuật (4,03M tham số)."),
                       ("Khóa tái lập: ", "RANDOM_SEED = 42, Test khóa đến GĐ 9."),
                   ], header_color=NAVY, bg=WHITE, body_sz=10.7)

    _add_picture_fit(s, FIG / "00_kien_truc_tong_the.png", 4.86, 1.68, 8.00, 5.08, frame_color=BORDER_BLUE, pad=0.06)

    # =========================================================================
    # SLIDE 4 — TỔNG QUAN DỮ LIỆU & LÀM SẠCH CHỐNG RÒ RỈ [TC2]
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 4, "TV2: Cù Khắc Thiên Bảo", "Dữ liệu & EDA",
                "Tổng quan Dữ liệu & Làm sạch chống rò rỉ [TC2]",
                "Nguồn: Kaggle kushagra3204/wheat-plant-diseases  •  Chuẩn hóa 15 nhãn (label_id 0–14)")

    # 4 KPI cards (Template 1 motif)
    kw, kg = 2.94, 0.205
    _add_kpi_card(s, 0.48 + 0 * (kw + kg), 1.68, kw, 1.28, "Ảnh gốc ban đầu", "14.154", "15 lớp bệnh & lá khỏe", SKY, 24)
    _add_kpi_card(s, 0.48 + 1 * (kw + kg), 1.68, kw, 1.28, "Ảnh hỏng / Trùng MD5", "0 / -3.267", "582 mâu thuẫn + 2.685 trùng", RUST, 21)
    _add_kpi_card(s, 0.48 + 2 * (kw + kg), 1.68, kw, 1.28, "Ảnh sạch duy nhất", "10.887", "Chuẩn hóa RGB 224×224", NAVY, 24)
    _add_kpi_card(s, 0.48 + 3 * (kw + kg), 1.68, kw, 1.28, "Giảm dung lượng đĩa", "-94,41%", "6.280,6 MB → 351,3 MB", EMERALD, 24)

    # Bottom left: Leakage audit & Pixel stats
    _add_info_card(s, 0.48, 3.16, 4.95, 1.88, "Phát hiện rò rỉ nghiêm trọng ở bộ chia gốc",
                   [
                       ("Valid gốc ↔ Test gốc: ", "295/295 mã MD5 trùng nhau 100%!"),
                       ("Xuyên tập Train gốc: ", "193 ảnh valid & 486 ảnh test trùng train."),
                       ("Xử lý triệt để: ", "Loại 256 nhóm MD5 mâu thuẫn nhãn (582 ảnh) và 2.685 bản sao trùng (1.689 nội tập, 996 xuyên tập)."),
                   ], header_color=RUST, bg=RUST_BG, border_color=RGBColor(0xF5, 0xC6, 0xB3), body_sz=10.5)
    _add_info_card(s, 0.48, 5.18, 4.95, 1.60, "Thông số điểm ảnh & hệ màu (tập Train)",
                   [
                       ("Miền pixel: ", "0–255 → chuẩn hóa ImageNet (μ≈0, σ≈1,07)."),
                       ("Trung bình RGB: ", "R = 115,0 | G = 121,1 | B = 83,0."),
                       ("Hệ màu gốc: ", "10.032 RGB, 820 RGBA, 34 P, 1 CMYK → RGB."),
                       ("Kích thước gốc: ", "Từ 44×31 px đến 6.000×6.600 px → 224×224."),
                   ], header_color=NAVY, bg=TINT_BG, body_sz=10.3)

    _add_picture_fit(s, FIG / "02_eda_sample_grid_15_classes.png", 5.62, 3.16, 7.24, 3.62, frame_color=BORDER_BLUE, pad=0.05)

    # =========================================================================
    # SLIDE 5 — CHIA TẬP 70/15/15 & CÂN BẰNG DỮ LIỆU [TC2]
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 5, "TV2: Cù Khắc Thiên Bảo", "Dữ liệu & EDA",
                "Chia tập 70/15/15 & Chiến lược Cân bằng dữ liệu [TC2]",
                "Loại bỏ cách chia lệch gốc (valid 2,12%) • Bảo toàn cụm near-duplicate dHash")

    _add_picture_fit(s, FIG / "02_eda_class_distribution.png", 0.48, 1.70, 7.75, 4.25, frame_color=BORDER_BLUE, pad=0.05)
    _add_text(s, 0.48, 6.02, 7.75, 0.72,
              "• Chia phân tầng bảo toàn cụm dHash 64-bit (Hamming ≤ 4: 1.173 cụm đa ảnh, 2.602 ảnh), seed = 42.\n"
              "• Kiểm chứng tự động: 0 trùng lặp MD5 và 0 rò rỉ cụm dHash xuyên Train / Validation / Test.",
              size=10.5, color=MUTED, line_spacing=1.28)

    _add_info_card(s, 8.42, 1.70, 4.44, 1.62, "Phân chia 3 tập cố định (Metadata)",
                   [
                       ("Train (69,91%): ", "7.611 ảnh — cập nhật trọng số."),
                       ("Val (15,05%): ", "1.638 ảnh — Early Stopping & chọn mô hình."),
                       ("Test (15,05%): ", "1.638 ảnh — KHÓA đến GĐ 9."),
                   ], header_color=NAVY, bg=WHITE, body_sz=10.8)
    _add_info_card(s, 8.42, 3.48, 4.44, 1.64, "Xử lý mất cân bằng (7,85×)",
                   [
                       ("Lệch lớn: ", "Yellow Rust 1.351 vs Stem Fly 172 ảnh."),
                       ("Trọng số √ (Train): ", "0,6631 (Yellow Rust) → 1,8608 (Stem Fly) giúp ổn định gradient."),
                       ("Thước đo chính: ", "Macro F1 (công bằng mọi lớp)."),
                   ], header_color=BLUE, bg=TINT_BG, body_sz=10.6)
    _add_info_card(s, 8.42, 5.28, 4.44, 1.48, "Augmentation giữ màu (Train only)",
                   [
                       "Lật ngang (0,5), lật dọc (0,3), xoay ±15°, cắt tỷ lệ 0,8–1,0.",
                       "ColorJitter nhẹ (hue = 0,02) vì sắc độ phân biệt rỉ sắt (54°–72°) và Healthy (69°).",
                   ], header_color=EMERALD, bg=EMERALD_BG, border_color=RGBColor(0x99, 0xE2, 0xD8), body_sz=10.5)

    # =========================================================================
    # SLIDE 6 — HỌC KHÔNG GIÁM SÁT & GIẢM CHIỀU DỮ LIỆU [TC2]
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 6, "TV2: Cù Khắc Thiên Bảo", "Học không giám sát",
                "Giảm chiều dữ liệu & Phân cụm không giám sát [TC2]",
                "Trích xuất ResNet50 đóng băng (2.048-D) → PCA → t-SNE / UMAP → K-Means (k = 5..25)")

    _add_picture_fit(s, FIG / "02_pca_explained_variance.png", 0.48, 1.68, 6.08, 3.38, frame_color=BORDER_BLUE, pad=0.05)
    _add_picture_fit(s, FIG / "02_tsne_umap_2d.png", 6.74, 1.68, 6.12, 3.38, frame_color=BORDER_BLUE, pad=0.05)

    # Bottom 3 quantitative cards
    cw3, g3 = 3.98, 0.22
    _add_kpi_card(s, 0.48 + 0 * (cw3 + g3), 5.24, cw3, 1.52, "PCA khớp trên tập Train",
                  "1.285 chiều", "Giữ 95,01% phương sai (80%: 588 | 99%: 1.770)", NAVY, 21, 10.5)
    _add_kpi_card(s, 0.48 + 1 * (cw3 + g3), 5.24, cw3, 1.52, "K-Means tại k = 15 (tập Train)",
                  "ARI = 0,1493", "NMI = 0,3443 • Purity = 39,31% • Sil = -0,0206", BLUE, 20, 10.5)
    _add_info_card(s, 0.48 + 2 * (cw3 + g3), 5.24, cw3, 1.52, "Top 3 cặp lớp chồng lấn (giả thuyết)",
                   [
                       ("Aphid ↔ Mite: ", "kNN 15,10% (cos 0,993)"),
                       ("Leaf Blight ↔ Tan Spot: ", "kNN 15,39% (cos 0,981)"),
                       ("Aphid ↔ Stem Fly: ", "kNN 10,28% (cos 0,996)"),
                   ], header_color=RUST, bg=RUST_BG, border_color=RGBColor(0xF5, 0xC6, 0xB3), title_sz=11.0, body_sz=10.1)

    # =========================================================================
    # SLIDE 7 — TIỀN XỬ LÝ TÁCH NỀN MOBILESAM [TC2]
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 7, "TV2: Cù Khắc Thiên Bảo", "Tiền xử lý SAM",
                "Tách nền tự động bằng MobileSAM (GĐ 6) [TC2]",
                "Chạy trên toàn bộ 10.887 ảnh 224×224 (GPU NVIDIA L4, ~7 phút 40 giây)")

    _add_info_card(s, 0.48, 1.68, 4.35, 1.54, "Cấu hình tách nền MobileSAM",
                   [
                       ("Prompt: ", "1 điểm dương tại tâm ảnh (112, 112)."),
                       ("Hậu cảnh: ", "Đặt về nền đen (pixel = 0)."),
                       ("Ngưỡng kiểm soát: ", "Diện tích mask ngoài 5%–97% → fallback giữ nguyên ảnh gốc."),
                   ], header_color=NAVY, bg=TINT_BG, body_sz=10.8)

    _add_kpi_card(s, 0.48, 3.38, 2.08, 1.38, "Tỷ lệ fallback chung", "28,54%", "10.887 ảnh toàn tập", RUST, 22, 9.8)
    _add_kpi_card(s, 2.75, 3.38, 2.08, 1.38, "Diện tích mask TB", "32,85%", "Nhiều ảnh chỉ giữ tâm", BLUE, 22, 9.8)

    _add_info_card(s, 0.48, 4.92, 4.35, 1.84, "Phân hóa mạnh theo bố cục lớp bệnh",
                   [
                       ("Tách tốt (fallback thấp): ", "Brown Rust 15,59% (mask 39,8%), Yellow Rust 18,73% (46,4%), Stem Fly 22,67%."),
                       ("Khó (ảnh bụi lúa dày/nền rối): ", "Septoria 58,17% (mask TB chỉ 12,6%!), Black Rust 42,42%, Mite 35,93%, Mildew 35,63%."),
                   ], header_color=EMERALD, bg=EMERALD_BG, border_color=RGBColor(0x99, 0xE2, 0xD8), body_sz=10.4)

    _add_picture_fit(s, FIG / "06_sam_before_after.png", 5.02, 1.68, 7.84, 5.08, frame_color=BORDER_BLUE, pad=0.05)

    # =========================================================================
    # SLIDE 8 — MỐC CƠ SỞ 5-FOLD CV & MÔ HÌNH 1: YOLO11S-CLS [TC3, TC4]
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 8, "TV3: Lê Đức Tuấn", "Mô hình 1: YOLO-cls",
                "Kiểm tra chéo 5-Fold & Mô hình 1: YOLO11s-cls [TC3, TC4]",
                "Đánh giá mốc cơ sở ML truyền thống và huấn luyện YOLO11s-cls trên Colab Pro A100-80GB")

    _add_text(s, 0.48, 1.66, 5.55, 0.30, "1. Mốc cơ sở ML truyền thống (PCA 1.285-D, 5-Fold CV)", size=12.0, bold=True, color=NAVY)
    _add_table(s, 0.48, 1.98, 5.55, 1.48,
               ["Mô hình", "CV Macro F1", "Val Acc", "Val Macro F1"],
               [
                   ["SVM-RBF (C=10, L2)", "0,8210 ± 0,0119", "0,8089", "0,7872"],
                   ["LightGBM", "0,7405 ± 0,0113", "0,7454", "0,7107"],
                   ["Random Forest", "0,7110 ± 0,0131", "0,6911", "0,6651"],
               ],
               [2.05, 1.45, 0.95, 1.10], highlight_rows=[0], font_sz=10.0)

    _add_text(s, 0.48, 3.60, 5.55, 0.30, "2. Kết quả trên tập Val — YOLO11s-cls (5,46M tham số)", size=12.0, bold=True, color=NAVY)
    _add_table(s, 0.48, 3.92, 5.55, 1.48,
               ["Kịch bản", "Epochs", "Val Acc", "Val Macro F1"],
               [
                   ["yolo_baseline_orig", "20", "0,8248", "0,7975"],
                   ["yolo_tuned_orig", "46 (ES)", "0,8431", "0,8185"],
                   ["yolo_tuned_sam", "50", "0,7698", "0,7360"],
               ],
               [2.15, 0.95, 1.15, 1.30], highlight_rows=[1], font_sz=10.0)

    _add_info_card(s, 0.48, 5.54, 5.55, 1.24, "Tinh chỉnh chính (Baseline → Tuned)",
                   [
                       "SGD (0,01, batch 16, dropout 0) → AdamW (lr0 0,001, batch 32, dropout 0,3, Cosine LR + Warmup 3 ep, patience 7, hsv_h=0,01).",
                       "Giữ imgsz = 224×224 đồng nhất với dữ liệu GĐ 1.",
                   ], header_color=BLUE, bg=TINT_BG, title_sz=11.0, body_sz=9.9)

    _add_picture_fit(s, FIG / "07_yolo_learning_curves.png", 6.24, 1.68, 6.62, 3.65, frame_color=BORDER_BLUE, pad=0.05)
    _add_rect(s, 6.24, 5.54, 6.62, 1.24, WHITE, border_color=BORDER_BLUE, border_pt=1.0, rounded=True, adj=0.06)
    _add_text(s, 6.42, 5.66, 6.26, 0.30, "Nhận xét nhanh đường cong học (YOLO11s-cls)", size=12.0, bold=True, color=NAVY)
    _add_bullets(s, 6.42, 5.96, 6.26, 0.78, [
        ("Tuned ảnh gốc: ", "Hội tụ cao hơn & dừng sớm ở epoch 46 (+0,0210 Val F1 vs Baseline)."),
        ("Tuned ảnh SAM: ", "Loss giảm chậm, thấp hơn ~0,0825 Val F1 do nền đen & fallback."),
    ], size=10.6, space_after=2.5)

    # =========================================================================
    # SLIDE 9 — MÔ HÌNH 2: EFFICIENTNET-B0 & TINH CHỈNH [TC3, TC5]
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 9, "TV4: Nguyễn Tấn Nghĩa", "Mô hình 2: CNN đối chứng",
                "Mô hình 2: EfficientNet-B0 & Fine-tuning 2 pha [TC3, TC5]",
                "Kiến trúc MBConv + Squeeze-and-Excitation (4,03M tham số) • Chấm Val Macro F1")

    _add_text(s, 0.48, 1.66, 5.55, 0.30, "1. Siêu tham số Baseline vs Tuned (Fine-tuning 2 pha)", size=12.0, bold=True, color=NAVY)
    _add_table(s, 0.48, 1.98, 5.55, 2.02,
               ["Siêu tham số", "Baseline", "Tuned"],
               [
                   ["Pha A (đóng băng) / Pha B", "2 ep / 15 ep", "3 ep / 40 ep"],
                   ["LR (backbone / head)", "1e-4 / 5e-4", "1e-4 / 5e-4 (Cosine)"],
                   ["Dropout / Label smoothing", "0,2 / 0,0", "0,3 / 0,1"],
                   ["Trọng số lớp (Loss)", "Đều (uniform)", "Căn bậc hai (Train)"],
                   ["Early Stopping (patience)", "Không (100)", "7 epoch (Val F1)"],
               ],
               [2.35, 1.45, 1.75], highlight_rows=[], font_sz=9.8)

    _add_text(s, 0.48, 4.18, 5.55, 0.30, "2. Kết quả trên tập Val — EfficientNet-B0 (A100-80GB)", size=12.0, bold=True, color=NAVY)
    _add_table(s, 0.48, 4.50, 5.55, 1.48,
               ["Kịch bản", "Best/Ran ep", "Val Acc", "Val Macro F1"],
               [
                   ["effnet_baseline_orig", "16 / 17", "0,8547", "0,8365"],
                   ["effnet_tuned_orig ★", "37 / 43", "0,8767", "0,8633"],
                   ["effnet_tuned_sam", "23 / 30", "0,7937", "0,7650"],
               ],
               [2.15, 1.15, 1.05, 1.20], highlight_rows=[1], font_sz=10.0)

    _add_rect(s, 0.48, 6.10, 5.55, 0.68, EMERALD_BG, border_color=EMERALD, border_pt=1.2, rounded=True, adj=0.14)
    _add_text(s, 0.62, 6.16, 5.28, 0.56,
              "★ CHỐT CHAMPION TRƯỚC KHI MỞ TEST: effnet_tuned_orig\nVal Macro F1 cao nhất toàn bộ 6 kịch bản = 0,8633 (+0,0268 vs Baseline)",
              size=10.4, bold=True, color=EMERALD, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18)

    _add_picture_fit(s, FIG / "08_cnn_learning_curves.png", 6.24, 1.68, 6.62, 3.65, frame_color=BORDER_BLUE, pad=0.05)
    _add_rect(s, 6.24, 5.54, 6.62, 1.24, WHITE, border_color=BORDER_BLUE, border_pt=1.0, rounded=True, adj=0.06)
    _add_text(s, 6.42, 5.66, 6.26, 0.30, "Lý do EfficientNet-B0 vượt trội YOLO11s-cls", size=12.0, bold=True, color=NAVY)
    _add_bullets(s, 6.42, 5.96, 6.26, 0.78, [
        ("Weighted CE + LS=0,1: ", "Cải thiện mạnh các lớp hiếm (Stem Fly) và chống quá khớp."),
        ("Fine-tuning 2 pha: ", "Ổn định head trước khi mở khóa toàn mạng với differential LR."),
    ], size=10.6, space_after=2.5)

    # =========================================================================
    # SLIDE 10 — ỨNG DỤNG DEMO GRADIO [TC6]
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 10, "TV4: Nguyễn Tấn Nghĩa", "Ứng dụng Demo",
                "Ứng dụng Web Demo tương tác (Gradio) [TC6]",
                "Nạp trực tiếp mô hình vô địch best_model_A.pth (EfficientNet-B0 Tuned – Ảnh gốc)")

    _add_rect(s, 0.48, 1.64, 12.38, 0.50, TINT_BG, border_color=BORDER_BLUE, border_pt=0.8, rounded=True, adj=0.22)
    _add_text(s, 0.62, 1.67, 12.10, 0.44,
              "✓ Tải ảnh / 6 ảnh mẫu tập Test   •   ✓ So sánh Ảnh gốc (224×224) & MobileSAM   •   ✓ Top-3 + triệu chứng TV   •   ✓ Local / Colab --share",
              size=10.4, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    _add_picture_fit(s, FIG / "09_demo_screenshot.png", 0.48, 2.30, 12.38, 4.52, frame_color=NAVY, pad=0.06)

    # =========================================================================
    # SLIDE 11 — LỰA CHỌN ĐỘ ĐO & BẢNG 4.1 TẬP TEST [TC4, TC5]
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 11, "TV1: Lê Minh Đoàn", "Đánh giá tập Test",
                "Lựa chọn độ đo & Bảng 4.1 tổng hợp trên Test [TC4, TC5]",
                "Mở tập Test (1.638 ảnh) duy nhất 1 lần sau khi đã khóa mô hình vô địch theo Val Macro F1")

    _add_info_card(s, 0.48, 1.66, 6.08, 1.24, "Vì sao chọn Macro F1 làm độ đo chính?",
                   [
                       "Tập dữ liệu lệch lớp 7,85× → Accuracy dễ che khuất lỗi ở lớp ít ảnh.",
                       "Macro F1 đánh giá bình đẳng 15 lớp bệnh, chú trọng cả Precision & Recall.",
                   ], header_color=EMERALD, bg=EMERALD_BG, border_color=RGBColor(0x99, 0xE2, 0xD8), body_sz=10.5)
    _add_info_card(s, 6.78, 1.66, 6.08, 1.24, "Vì sao KHÔNG dùng chỉ số IoU?",
                   [
                       "IoU đo chồng lấn khung bao / mặt nạ (Detection / Segmentation).",
                       "Bài toán chỉ có nhãn lớp toàn ảnh, không có mask ground-truth cho SAM.",
                   ], header_color=RUST, bg=RUST_BG, border_color=RGBColor(0xF5, 0xC6, 0xB3), body_sz=10.5)

    _add_text(s, 0.48, 3.06, 12.38, 0.28, "Bảng 4.1: So sánh công bằng 6 kịch bản trên tập kiểm tra độc lập (n = 1.638 ảnh)",
              size=12.0, bold=True, color=NAVY)
    _add_table(s, 0.48, 3.38, 12.38, 2.74,
               ["Kịch bản", "Dữ liệu", "Val F1", "Test Acc", "Precision", "Recall", "Macro F1", "Weighted F1", "ms/ảnh"],
               [
                   ["1. YOLO11s-cls (Baseline)", "Ảnh gốc", "0,7975", "0,8266", "0,8181", "0,7966", "0,8048", "0,8266", "6,15"],
                   ["2. YOLO11s-cls (Tuned)", "Ảnh gốc", "0,8185", "0,8327", "0,8342", "0,8047", "0,8147", "0,8351", "6,29"],
                   ["3. YOLO11s-cls (Tuned)", "Ảnh qua SAM", "0,7360", "0,7503", "0,7302", "0,6978", "0,7060", "0,7465", "5,92"],
                   ["4. EfficientNet-B0 (Baseline)", "Ảnh gốc", "0,8365", "0,8309", "0,8185", "0,8135", "0,8130", "0,8330", "14,68"],
                   ["5. EfficientNet-B0 (Tuned) ★", "Ảnh gốc", "0,8633", "0,8510", "0,8325", "0,8350", "0,8323", "0,8523", "15,26"],
                   ["6. EfficientNet-B0 (Tuned)", "Ảnh qua SAM", "0,7650", "0,7643", "0,7463", "0,7377", "0,7378", "0,7656", "14,69"],
               ],
               [3.15, 1.50, 1.00, 1.10, 1.15, 1.05, 1.15, 1.28, 1.00],
               highlight_rows=[4], font_sz=10.6)

    _add_rect(s, 0.48, 6.28, 12.38, 0.52, TINT_BG, border_color=BORDER_BLUE, border_pt=0.8, rounded=True, adj=0.20)
    _add_text(s, 0.62, 6.32, 12.10, 0.44,
              "EfficientNet-B0 (Tuned): dẫn đầu Macro F1 (+0,0176 vs YOLO-cls Tuned)   |   YOLO11s-cls (Tuned): nhanh gấp 2,4× (6,29 vs 15,26 ms/ảnh)   |   Mốc SVM-RBF: 0,7818 Test F1",
              size=9.9, bold=True, color=NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # =========================================================================
    # SLIDE 12 — PHÂN TÍCH MA TRẬN NHẦM LẪN & KHÉP VÒNG GĐ 2 [TC4, TC5]
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 12, "TV1: Lê Minh Đoàn", "Phân tích lỗi sai",
                "Ma trận nhầm lẫn & Khép vòng giả thuyết GĐ 2 [TC5]",
                "Mô hình vô địch: EfficientNet-B0 (Tuned) – Ảnh gốc  •  Test Macro F1 = 0,8323")

    _add_picture_fit(s, FIG / "09_confusion_matrix_best.png", 0.48, 1.66, 6.85, 5.14, frame_color=BORDER_BLUE, pad=0.04)

    _add_info_card(s, 7.56, 1.66, 5.30, 1.62, "Các lớp nhận diện xuất sắc nhất (F1 cao)",
                   [
                       ("Yellow Rust: ", "F1 = 0,9804 (Recall 98,5% trên 203 ảnh)."),
                       ("Fusarium Head Blight: ", "F1 = 0,9424  •  Healthy: 0,9169."),
                       ("Brown Rust: ", "0,9038  •  Septoria: 0,8929  •  Mildew: 0,8869."),
                   ], header_color=EMERALD, bg=EMERALD_BG, border_color=RGBColor(0x99, 0xE2, 0xD8), body_sz=10.6)
    _add_info_card(s, 7.56, 3.44, 5.30, 1.72, "Khép vòng với các cặp chồng lấn ở GĐ 2",
                   [
                       ("Leaf Blight ↔ Tan Spot: ", "Khó nhất! F1 = 0,6264 & 0,6154 (nhầm Leaf Blight → Tan Spot tới 19%, ngược lại 6%)."),
                       ("Mite ↔ Aphid: ", "Nhầm 8% và 4% do côn trùng nhỏ bị mờ ở 224×224."),
                       ("Stem Fly (lớp hiếm, 26 ảnh test): ", "Vẫn đạt F1 = 0,7843 nhờ trọng số √."),
                   ], header_color=RUST, bg=RUST_BG, border_color=RGBColor(0xF5, 0xC6, 0xB3), body_sz=10.4)
    _add_info_card(s, 7.56, 5.32, 5.30, 1.48, "Mức độ an toàn nông học (FN → Healthy)",
                   [
                       "Tỷ lệ cây bệnh bị đoán nhầm thành lá khỏe (Healthy) giữ ở mức rất thấp trên toàn bảng.",
                       "Cao nhất chỉ 4% (Black Rust, Brown Rust), 3% (Mildew), 2% (Septoria), gần 0% ở đa số lớp khác.",
                   ], header_color=NAVY, bg=TINT_BG, body_sz=10.6)

    # =========================================================================
    # SLIDE 13 — PHÂN TÍCH TÁC ĐỘNG CỦA TIỀN XỬ LÝ SAM [TC5]
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 13, "TV1: Lê Minh Đoàn", "Tác động của SAM",
                "SAM có giúp tăng Macro F1 không? Phân tích định lượng [TC5]",
                "Kiểm chứng giả thuyết tiền xử lý tách nền bằng thực nghiệm đối chứng công bằng")

    _add_picture_fit(s, FIG / "09_sam_effect.png", 0.48, 1.74, 5.95, 4.30, frame_color=BORDER_BLUE, pad=0.06)
    _add_rect(s, 0.48, 6.18, 5.95, 0.64, RUST_BG, border_color=RUST, border_pt=1.0, rounded=True, adj=0.14)
    _add_text(s, 0.58, 6.22, 5.75, 0.56,
              "Kết luận: MobileSAM (1 điểm tâm) làm GIẢM mạnh Test Macro F1\n"
              "YOLO11s-cls: 0,8147 → 0,7060 (-0,1087)  |  EfficientNet-B0: 0,8323 → 0,7378 (-0,0945)",
              size=9.4, bold=True, color=RUST, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.22)

    # Template 1 Key Findings numbered cards
    _add_numbered_card(s, 6.68, 1.74, 6.18, 1.48, "01",
                       "Suy giảm nhất quán trên cả hai kiến trúc",
                       "Tách nền làm giảm ~9,5 đến 10,9 điểm phần trăm Macro F1 trên tập kiểm tra độc lập "
                       "ở cả nhánh YOLO11s-cls lẫn CNN đối chứng EfficientNet-B0.",
                       bg=TINT_CARD, accent=RUST)
    _add_numbered_card(s, 6.68, 3.44, 6.18, 1.56, "02",
                       "Nguyên nhân định lượng từ Giai đoạn 6",
                       "Fallback cao 28,54% (riêng Septoria 58,17%) khiến dữ liệu lẫn nền đen & nền thật. "
                       "Diện tích mask TB chỉ 32,85% làm cắt mất triệu chứng rìa lá (như minh họa trên Demo).",
                       bg=TINT_BG, accent=BLUE)
    _add_numbered_card(s, 6.68, 5.22, 6.18, 1.58, "03",
                       "Bài học khoa học & giá trị đối chứng",
                       "Với ảnh đồng ruộng không có mask chuẩn, ảnh gốc + Augmentation giữ màu tối ưu hơn "
                       "SAM đơn điểm nền đen. Cần prompt đa điểm hoặc Grounded-SAM ở hướng phát triển.",
                       bg=EMERALD_BG, accent=EMERALD, title_color=EMERALD)

    # =========================================================================
    # SLIDE 14 — KẾT LUẬN, HẠN CHẾ & HƯỚNG PHÁT TRIỂN (Template 2 Slide 9 Navy!)
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _add_chrome(s, 14, "TV1: Lê Minh Đoàn", "Kết luận & Hướng mở rộng",
                "Kết luận, Hạn chế & Hướng phát triển [TC5, TC6]",
                "Đạt trọn 3 mục tiêu đề ra  •  Mã nguồn tái lập hoàn toàn với RANDOM_SEED = 42")

    # Full dramatic Deep Navy card (inspired by Template 2 Slide 9)
    _add_rect(s, 0.48, 1.70, 12.38, 5.08, NAVY, border_color=SKY, border_pt=2.0, rounded=True, adj=0.04)
    _add_dot_grid(s, 11.42, 1.88, cols=5, rows=3, step=0.22, r=0.045, color=RGBColor(0x28, 0x4A, 0x85))

    _add_text(s, 0.90, 2.02, 5.5, 0.42, "●  KẾT LUẬN CHÍNH", size=16.5, bold=True, color=RGBColor(0x7D, 0xD3, 0xFC))
    _add_bullets(s, 0.90, 2.55, 5.55, 3.65, [
        ("Dữ liệu sạch tuyệt đối: ", "Loại 3.267 ảnh trùng/mâu thuẫn MD5, chia 70/15/15 theo cụm dHash (10.887 ảnh sạch, 0 rò rỉ)."),
        ("Mô hình vô địch: ", "EfficientNet-B0 (Tuned) ảnh gốc đạt Val F1 0,8633 • Test Acc 85,10% • Test Macro F1 0,8323."),
        ("Lựa chọn tốc độ: ", "YOLO11s-cls (Tuned) đạt Test F1 0,8147 nhưng nhanh gấp 2,4× (6,29 ms/ảnh)."),
        ("Kiểm chứng SAM: ", "Chứng minh định lượng MobileSAM 1 điểm tâm làm giảm F1 ~9,5–10,9 điểm phần trăm."),
        ("Sản phẩm & Tái lập: ", "Đóng gói Demo Gradio + script CLI/Colab chạy lại 1 lệnh (seed = 42)."),
    ], size=12.2, color=RGBColor(0xE2, 0xEC, 0xFC), bold_prefix_color=WHITE, space_after=8.0, line_spacing=1.24)

    _add_rect(s, 6.68, 2.15, 0.03, 4.15, RGBColor(0x3B, 0x62, 0xA0))

    _add_text(s, 6.98, 2.02, 5.4, 0.42, "●  HẠN CHẾ & HƯỚNG PHÁT TRIỂN", size=16.5, bold=True, color=RGBColor(0x93, 0xC5, 0xFD))
    _add_bullets(s, 6.98, 2.55, 5.45, 3.65, [
        ("Hạn chế hiện tại: ", "SAM đơn điểm fallback 28,54%; ảnh 224×224 làm mờ rệp/nhện nhỏ; Leaf Blight ↔ Tan Spot còn nhầm 19%; Stem Fly ít mẫu (172 ảnh)."),
        ("Cải tiến tách nền: ", "Thử gợi ý đa điểm (grid3) hoặc Grounded-SAM / SAM 2 kết hợp làm mờ nền nhẹ thay vì cắt đen."),
        ("Mở rộng Detection: ", "Dùng SAM tạo nhãn bounding box bán tự động cho bài toán phát hiện nhiều ổ bệnh (Multi-lesion)."),
        ("Triển khai thực tế: ", "Lượng tử hóa FP16/INT8 và xuất ONNX / TFLite chạy trên điện thoại ngoài đồng ruộng."),
    ], size=12.2, color=RGBColor(0xE2, 0xEC, 0xFC), bold_prefix_color=WHITE, space_after=8.5, line_spacing=1.24)

    _add_pill(s, 0.90, 6.18, 11.55, 0.36,
              "Lệnh tái lập:  python run_pipeline.py --stage A   |   Colab: colab/DoAn_TTNT_AutoTrain.ipynb   |   Demo: python -m src.app_demo",
              fill_color=NAVY_SOFT, text_color=RGBColor(0xDB, 0xEA, 0xFE), size=9.6, bold=False)

    # =========================================================================
    # SLIDE 15 — CẢM ƠN & HỎI ĐÁP (Template 1 Slide 13)
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_slide_bg(s, WHITE)
    _add_left_accent_bar(s, width=0.28)
    _add_oval(s, 8.95, 1.35, 5.10, 5.10, fill_color=RGBColor(0xA6, 0xCA, 0xFC))
    _add_oval(s, 9.25, -2.55, 4.70, 4.70, fill_color=None, border_color=SKY, border_pt=2.5)
    _add_donut(s, 8.70, 4.65, 5.20, SKY, thickness=0.23)
    _add_dot_grid(s, 0.72, 6.20, cols=6, rows=3, step=0.19, r=0.05, color=SKY_LIGHT)

    _add_pill(s, 0.72, 0.65, 3.8, 0.36, "KẾT THÚC BÁO CÁO  •  Q & A", fill_color=BLUE, size=10.5)
    _add_text(s, 0.72, 1.78, 8.0, 1.85, "CẢM ƠN THẦY\nVÀ CÁC BẠN!", size=46, bold=True, color=NAVY, line_spacing=1.10)
    _add_rect(s, 0.72, 3.72, 2.3, 0.08, SKY)
    _add_text(s, 0.72, 3.98, 7.6, 0.55,
              "Nhóm 1 sẵn sàng Demo trực tiếp và trả lời các câu hỏi phản biện.",
              size=16.0, color=SLATE)

    _add_rect(s, 0.72, 4.78, 0.08, 1.12, SKY)
    _add_text(s, 0.94, 4.76, 7.5, 0.30, "Mã nguồn & Tài liệu (GitHub công khai):", size=11.5, bold=True, color=NAVY)
    _add_text(s, 0.94, 5.08, 7.5, 0.85,
              "GitHub:  https://github.com/Kido2635/DoAn_TTNT_WheatDisease_Nhom1\n"
              "Thành viên: Đoàn (23130105) • Bảo (23130005) • Tuấn (23130060) • Nghĩa (23130173)",
              size=11.5, color=MUTED, line_spacing=1.42)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved PPTX: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1e6:.2f} MB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build_slides()
