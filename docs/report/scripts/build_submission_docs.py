# -*- coding: utf-8 -*-
"""Tạo 2 tài liệu Word phục vụ thuyết trình và nộp đồ án:
1. Nop_Bai_DoAn_TTNT/03_Kich_Ban_va_Phan_Bien/Kich_Ban_Thuyet_Trinh_va_Hoi_Dap.docx
2. Nop_Bai_DoAn_TTNT/04_Danh_Gia_Thanh_Vien/Phieu_Danh_Gia_Thanh_Vien_Cuoi_Ky.docx

Chạy từ thư mục gốc dự án:
    python docs/report/scripts/build_submission_docs.py
"""

from __future__ import annotations

from pathlib import Path
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

PROJECT = Path(__file__).resolve().parents[3]
OUT_SCRIPT = PROJECT / "Nop_Bai_DoAn_TTNT" / "03_Kich_Ban_va_Phan_Bien" / "Kich_Ban_Thuyet_Trinh_va_Hoi_Dap.docx"
OUT_EVAL = PROJECT / "Nop_Bai_DoAn_TTNT" / "04_Danh_Gia_Thanh_Vien" / "Phieu_Danh_Gia_Thanh_Vien_Cuoi_Ky.docx"

NAVY = RGBColor(0x0F, 0x2B, 0x5B)
BLACK = RGBColor(0x00, 0x00, 0x00)
MUTED = RGBColor(0x47, 0x55, 0x69)
HDR_BG = "F2F2F2"
ACCENT_BG = "EFF5FD"


def _set_font(run, size=12, bold=False, italic=False, color=BLACK, name="Times New Roman"):
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def _setup_doc():
    doc = Document()
    s = doc.sections[0]
    s.page_width = Cm(21.0)
    s.page_height = Cm(29.7)
    s.left_margin = Cm(2.2)
    s.right_margin = Cm(1.8)
    s.top_margin = Cm(2.0)
    s.bottom_margin = Cm(2.0)
    # Clean footer page number
    fp = s.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run()
    _set_font(r1, size=10.5, color=MUTED)
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin"); r1._r.append(fld1)
    r2 = fp.add_run()
    _set_font(r2, size=10.5, color=MUTED)
    it = OxmlElement("w:instrText"); it.text = " PAGE "; r2._r.append(it)
    r3 = fp.add_run()
    _set_font(r3, size=10.5, color=MUTED)
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end"); r3._r.append(fld2)
    return doc


def _set_grid_borders(table, color="555555", sz="4"):
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    ))


def _set_widths(table, widths_cm):
    tblPr = table._tbl.tblPr
    tot = sum(int(round(w * 566.929)) for w in widths_cm)
    for tag in ("w:tblW", "w:tblLayout"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    tblW = OxmlElement("w:tblW"); tblW.set(qn("w:w"), str(tot)); tblW.set(qn("w:type"), "dxa"); tblPr.append(tblW)
    tblL = OxmlElement("w:tblLayout"); tblL.set(qn("w:type"), "fixed"); tblPr.append(tblL)
    old_g = table._tbl.find(qn("w:tblGrid"))
    if old_g is not None:
        table._tbl.remove(old_g)
    tg = OxmlElement("w:tblGrid")
    for w in widths_cm:
        gc = OxmlElement("w:gridCol"); gc.set(qn("w:w"), str(int(round(w * 566.929)))); tg.append(gc)
    table._tbl.insert(1, tg)
    for row in table.rows:
        for i, w in enumerate(widths_cm):
            tcPr = row.cells[i]._tc.get_or_add_tcPr()
            old_tw = tcPr.find(qn("w:tcW"))
            if old_tw is not None:
                tcPr.remove(old_tw)
            tcW = OxmlElement("w:tcW"); tcW.set(qn("w:w"), str(int(round(w * 566.929)))); tcW.set(qn("w:type"), "dxa")
            tcPr.append(tcW)


def _shade(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:shd"))
    if old is not None:
        tcPr.remove(old)
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>'))


def _margins(cell, t=65, b=65, l=85, r=85):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:tcMar"))
    if old is not None:
        tcPr.remove(old)
    tcMar = OxmlElement("w:tcMar")
    for side, v in (("top", t), ("bottom", b), ("left", l), ("right", r)):
        m = OxmlElement(f"w:{side}"); m.set(qn("w:w"), str(v)); m.set(qn("w:type"), "dxa"); tcMar.append(m)
    tcPr.append(tcMar)


def _cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def _repeat_hdr(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def _p(doc, text, sz=11.5, bold=False, italic=False, color=BLACK, align=WD_ALIGN_PARAGRAPH.LEFT, sb=0, sa=4, ls=1.28):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(sb)
    p.paragraph_format.space_after = Pt(sa)
    p.paragraph_format.line_spacing = ls
    r = p.add_run(text)
    _set_font(r, size=sz, bold=bold, italic=italic, color=color)
    return p


def _add_table(doc, headers, rows, widths, aligns=None, font_sz=10.0, pad_v=60):
    aligns = aligns or [WD_ALIGN_PARAGRAPH.LEFT] * len(headers)
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_grid_borders(tbl)
    _set_widths(tbl, widths)
    _repeat_hdr(tbl.rows[0])
    _cant_split(tbl.rows[0])
    for j, h in enumerate(headers):
        c = tbl.rows[0].cells[j]
        _shade(c, HDR_BG); _margins(c, t=pad_v, b=pad_v, l=75, r=75)
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.12
        _set_font(p.add_run(h), size=font_sz, bold=True, color=BLACK)
    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        _cant_split(row)
        for j, val in enumerate(rdata):
            c = row.cells[j]
            _shade(c, "FFFFFF"); _margins(c, t=pad_v, b=pad_v, l=75, r=75)
            c.vertical_alignment = WD_ALIGN_VERTICAL.TOP if len(val) > 80 else WD_ALIGN_VERTICAL.CENTER
            p = c.paragraphs[0]; p.alignment = aligns[j]
            p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.18
            _set_font(p.add_run(val), size=font_sz, color=BLACK)
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(4); sp.paragraph_format.line_spacing = 1.0
    return tbl


def build_script_doc():
    doc = _setup_doc()
    _p(doc, "TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN – ĐHQG TP.HCM", 11.5, True, align=WD_ALIGN_PARAGRAPH.CENTER, sa=1)
    _p(doc, "KHOA VẬT LÝ – VẬT LÝ KỸ THUẬT  •  MÔN TRÍ TUỆ NHÂN TẠO (PET10117)", 10.5, False, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, sa=10)
    _p(doc, "KỊCH BẢN THUYẾT TRÌNH & BỘ CÂU HỎI PHẢN BIỆN", 16, True, color=NAVY, align=WD_ALIGN_PARAGRAPH.CENTER, sa=3)
    _p(doc, "Đề tài: Nhận diện và phân loại bệnh cây lúa mì ứng dụng tiền xử lý SAM kết hợp YOLO-cls và mạng CNN (Hướng A)",
       11.5, False, True, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, sa=6)
    _p(doc, "GVHD: TS. Bùi Đức Thanh   •   Nhóm 1   •   Khớp bộ slide: Slide_Bao_Cao_DoAn_TTNT_Nhom1.pptx (15 slide, 14,5 phút)",
       10.5, True, color=BLACK, align=WD_ALIGN_PARAGRAPH.CENTER, sa=10)

    # Part 1: Timing overview
    _p(doc, "PHẦN 1. PHÂN BỔ THỜI LƯỢNG THUYẾT TRÌNH (TỔNG 14,5 PHÚT)", 13, True, color=NAVY, sb=4, sa=5)
    _p(doc, "Bám sát khung quy định 12–15 phút của giảng viên và bản phân công đã nộp (BaoCaophancong (1).docx, Mục 5.2), "
            "cả 4 thành viên lần lượt trình bày đúng phần việc phụ trách:", 11, sa=5, align=WD_ALIGN_PARAGRAPH.JUSTIFY)

    _add_table(
        doc,
        ["Phần", "Slide", "Người trình bày", "Nội dung trọng tâm", "Thời lượng"],
        [
            ["1", "1 – 3", "TV1: Lê Minh Đoàn\n(23130105)", "Chào hỏi, đặt vấn đề, 3 mục tiêu, phân công nhóm, lý do chọn Hướng A & kiến trúc tổng thể.", "2,5 phút"],
            ["2", "4 – 7", "TV2: Cù Khắc Thiên Bảo\n(23130005)", "EDA, làm sạch chống rò rỉ MD5, chia 70/15/15 (dHash), cân bằng lớp, PCA/t-SNE/K-Means & MobileSAM.", "3,5 phút"],
            ["3", "8", "TV3: Lê Đức Tuấn\n(23130060)", "Mốc cơ sở 5-Fold CV (SVM/LightGBM/RF), kiến trúc YOLO11s-cls & so sánh Baseline/Tuned.", "3,0 phút"],
            ["4", "9 – 10", "TV4: Nguyễn Tấn Nghĩa\n(23130173)", "Mô hình đối chứng EfficientNet-B0 (fine-tuning 2 pha), tối ưu siêu tham số & chạy Demo Gradio trực tiếp.", "3,5 phút"],
            ["5", "11 – 15", "TV1: Lê Minh Đoàn\n(23130105)", "Độ đo (Macro F1 vs IoU), Bảng 4.1 tập Test, ma trận nhầm lẫn, tác động SAM & kết luận.", "2,0 phút"],
        ],
        [1.1, 1.5, 4.0, 8.2, 2.2],
        [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.CENTER],
        font_sz=10.0,
    )

    # Part 2: Slide-by-slide script
    _p(doc, "PHẦN 2. KỊCH BẢN LỜI THOẠI CHI TIẾT TỪNG SLIDE (SLIDE 1 – 15)", 13, True, color=NAVY, sb=8, sa=5)
    _p(doc, "Lưu ý khi quay video: đọc tự nhiên theo ý chính, không đọc nguyên văn báo cáo; ở Slide 10 mở sẵn cửa sổ "
            "http://127.0.0.1:7860 để thao tác dự đoán trực tiếp (hoặc dự phòng dùng ngay ảnh chụp trên Slide).",
       10.5, italic=True, color=MUTED, sa=6)

    slide_scripts = [
        ("1\n(0,5p)", "TV1\nĐoàn", "Chào thầy và các bạn. Em là Lê Minh Đoàn, trưởng Nhóm 1. Hôm nay nhóm em xin báo cáo đồ án môn Trí tuệ nhân tạo với đề tài: Nhận diện và phân loại bệnh cây lúa mì ứng dụng tiền xử lý SAM kết hợp YOLO-cls và mạng CNN, dưới sự hướng dẫn của TS. Bùi Đức Thanh. Các thành viên cùng thực hiện gồm Cù Khắc Thiên Bảo, Lê Đức Tuấn và Nguyễn Tấn Nghĩa."),
        ("2\n(1,0p)", "TV1\nĐoàn", "Đề tài xuất phát từ thực tế bệnh và sâu hại lúa mì gây thiệt hại lớn, trong khi giám định bằng mắt thường chậm và dễ nhầm lẫn. Nhóm đặt 3 mục tiêu: (1) làm sạch, chống rò rỉ dữ liệu, chia 70/15/15 và tích hợp tách nền SAM; (2) huấn luyện, tối ưu YOLO11s-cls và EfficientNet-B0 trên ảnh gốc và ảnh qua SAM; (3) đánh giá khách quan trên tập Test bằng Macro F1 và đóng gói Demo Gradio. Bốn vai trò được phân công rõ như trên màn hình để mỗi người phụ trách trọn một mắt xích."),
        ("3\n(1,0p)", "TV1\nĐoàn", "Điểm quan trọng về dữ liệu là tập Wheat Plant Diseases chỉ có nhãn phân loại toàn ảnh, không có bounding box hay mask. Vì vậy R-CNN hay YOLO Detection không dùng trực tiếp được. Nhóm chuyển sang Hướng A: dùng MobileSAM tách nền không cần nhãn lớp, sau đó đối chứng bằng hai mô hình phân loại là YOLO11s-cls và EfficientNet-B0. Toàn bộ pipeline ở Hình 1.1 khóa RANDOM_SEED bằng 42 và giữ tập Test khóa kín đến Giai đoạn 9. Tiếp theo, em xin mời bạn Thiên Bảo trình bày phần dữ liệu và SAM."),
        ("4\n(1,0p)", "TV2\nBảo", "Cảm ơn Đoàn. Em là Thiên Bảo, phụ trách dữ liệu và SAM. Tập Kaggle gốc gồm 14.154 ảnh thuộc 15 lớp. Khi kiểm tra bằng PIL, không có ảnh hỏng; nhưng kiểm toán MD5 phát hiện rò rỉ rất nghiêm trọng ở bộ chia gốc: toàn bộ 295 mã MD5 của valid gốc đều trùng với test gốc, đồng thời 193 ảnh valid và 486 ảnh test trùng với train gốc. Nhóm đã loại 582 ảnh mâu thuẫn nhãn và 2.685 bản sao trùng, còn 10.887 ảnh sạch. Sau khi chuyển RGB và resize 224×224, dung lượng giảm 94,41% từ 6.280,6 MB xuống 351,3 MB."),
        ("5\n(0,9p)", "TV2\nBảo", "Vì tập valid gốc chỉ có 2,12%, nhóm chia lại phân tầng theo tỷ lệ 70/15/15 với seed 42, đồng thời bảo toàn từng cụm gần trùng dHash 64-bit (1.173 cụm đa ảnh). Kết quả thu được 7.611 ảnh Train, 1.638 ảnh Val và 1.638 ảnh Test, không có MD5 hay cụm dHash nào giao nhau. Dữ liệu lệch lớp 7,85 lần giữa Yellow Rust (1.351 ảnh) và Stem Fly (172 ảnh), nên nhóm tính trọng số lớp căn bậc hai chỉ trên Train và dùng Macro F1. Ngoài ra, vì sắc độ Hue phân biệt rõ các loại rỉ sắt, chính sách Augmentation chỉ xoay/lật nhẹ và giữ hue rất nhỏ ở mức 0,02."),
        ("6\n(0,8p)", "TV2\nBảo", "Nhóm dùng ResNet50 đóng băng trích vector 2.048 chiều, chuẩn hóa và giảm chiều PCA trên Train: cần tới 1.285 thành phần để giữ 95,01% phương sai. Trên t-SNE/UMAP và K-Means, tại k = 15 chỉ đạt ARI = 0,1493, NMI = 0,3443, Purity = 39,31% và Silhouette = -0,0206. Nhóm xác định trước 3 cặp bệnh chồng lấn mạnh nhất là Aphid–Mite (15,10%), Leaf Blight–Tan Spot (15,39%) và Aphid–Stem Fly (10,28%), làm giả thuyết đối chứng cho các mô hình học sâu phía sau."),
        ("7\n(0,8p)", "TV2\nBảo", "Ở bước tách nền, nhóm chạy MobileSAM trên GPU L4 với 1 điểm prompt ở tâm ảnh (112, 112), phủ đen vùng nền và đặt ngưỡng diện tích mask từ 5% đến 97%; ngoài ngưỡng sẽ fallback giữ ảnh gốc. Trên 10.887 ảnh, tỷ lệ fallback chung là 28,54% và diện tích mask trung bình 32,85%. SAM tách tốt ảnh 1 lá rõ như Brown Rust (fallback 15,59%) hay Yellow Rust (18,73%), nhưng kém ở ảnh chụp bụi lúa rối như Septoria (fallback 58,17%, mask chỉ 12,61%). Tiếp theo xin mời bạn Đức Tuấn trình bày mốc cơ sở và mô hình YOLO-cls."),
        ("8\n(3,0p)", "TV3\nTuấn", "Em là Lê Đức Tuấn, phụ trách nhánh YOLO-cls. Trước khi train học sâu, nhóm dựng mốc cơ sở bằng kiểm tra chéo 5-Fold trên đặc trưng PCA 1.285 chiều với RandomizedSearchCV. SVM-RBF dẫn đầu với CV Macro F1 đạt 0,8210 ± 0,0119 và Val Macro F1 = 0,7872, vượt xa LightGBM (0,7107) và Random Forest (0,6651) do dữ liệu liên tục dày đặc. Chuyển sang học sâu trên GPU Colab Pro A100-80GB, nhóm dùng YOLO11s-cls (5,46 triệu tham số, tiền huấn luyện ImageNet) chạy 3 kịch bản ở 224×224. Khi tinh chỉnh từ SGD 0,01 sang AdamW 0,001, batch 32, Cosine LR kèm warmup 3 epoch, dropout 0,3, early stopping patience 7 và hsv_h = 0,01, Val Macro F1 trên ảnh gốc tăng từ 0,7975 lên 0,8185 (+0,0210). Tuy nhiên nhánh ảnh qua SAM tụt xuống chỉ còn 0,7360 dù chạy đủ 50 epoch, báo hiệu việc mất biên lá và nền đen làm khó mô hình. Tiếp theo, xin mời bạn Tấn Nghĩa trình bày EfficientNet-B0 và Demo."),
        ("9\n(1,7p)", "TV4\nNghĩa", "Cảm ơn Tuấn. Em là Tấn Nghĩa, phụ trách mô hình CNN đối chứng và Demo. Nhóm chọn EfficientNet-B0 (4,03 triệu tham số) nhờ kiến trúc MBConv và Squeeze-and-Excitation gọn nhẹ nhưng mạnh. Nhóm áp dụng fine-tuning 2 pha: pha A đóng băng backbone làm ấm head với AdamW lr = 1e-3; pha B mở toàn mạng với differential LR (1e-4 cho backbone, 5e-4 cho head) và lịch Cosine. Bản Tuned bổ sung trọng số lớp căn bậc hai, label smoothing 0,1, dropout 0,3 và dừng sớm patience 7 theo Val Macro F1. Kết quả trên tập kiểm định tăng từ 0,8365 lên 0,8633 ở epoch 37 — cao nhất toàn bộ 6 kịch bản nên được chốt làm mô hình vô địch TRƯỚC khi mở tập Test. Tương tự YOLO-cls, nhánh ảnh SAM giảm còn 0,7650."),
        ("10\n(1,8p)", "TV4\nNghĩa", "Đây là giao diện Demo web Gradio nhóm xây dựng, tự động nạp trọng số best_model_A.pth của mô hình vô địch. [Thao tác demo trực tiếp khoảng 1 phút: chọn 1 ảnh mẫu tập Test → tích hiển thị bước SAM → bấm Dự đoán]. Ví dụ trên ảnh Tan Spot này, mô hình dự đoán chính xác Tan Spot với độ tin cậy 91,7% và hiển thị mô tả triệu chứng tiếng Việt. Anh chị cũng thấy rất trực quan vì sao ảnh sau SAM lại bị cắt: với 1 điểm tâm, MobileSAM chỉ khoanh đúng vết đốm nâu ở giữa lá thay vì cả chiếc lá. Em xin mời bạn Đoàn tổng hợp kết quả Test và kết luận."),
        ("11\n(0,7p)", "TV1\nĐoàn", "Em xin tổng hợp kết quả đánh giá cuối cùng. Vì lệch lớp 7,85 lần, nhóm dùng Macro F1 làm độ đo chính để không bỏ sót lớp ít ảnh, và không dùng IoU vì bài toán chỉ có nhãn phân loại toàn ảnh chứ không có bbox hay mask chuẩn. Mở tập Test 1.638 ảnh duy nhất 1 lần ở Bảng 4.1: EfficientNet-B0 Tuned ảnh gốc tiếp tục dẫn đầu với Test Accuracy 0,8510, Test Macro F1 0,8323 và Weighted F1 0,8523. Trong khi đó, YOLO11s-cls Tuned đạt 0,8147 nhưng suy luận nhanh gấp 2,4 lần (6,29 ms so với 15,26 ms mỗi ảnh). Cả hai đều vượt mốc SVM-RBF (0,7818)."),
        ("12\n(0,5p)", "TV1\nĐoàn", "Trên ma trận nhầm lẫn của mô hình vô địch, các lớp đặc trưng rõ đạt F1 rất cao như Yellow Rust (0,9804), Fusarium (0,9424), Healthy (0,9169), Septoria (0,8929). Khép vòng với giả thuyết ở Giai đoạn 2, sai số lớn nhất vẫn là cặp Leaf Blight ↔ Tan Spot (19% nhầm Leaf Blight sang Tan Spot) và Mite ↔ Aphid (8%). Riêng lớp hiếm Stem Fly vẫn đạt F1 = 0,7843 nhờ trọng số căn bậc hai. Đặc biệt, tỷ lệ bệnh bị đoán nhầm thành Healthy tối đa chỉ 4%, rất an toàn về mặt nông học."),
        ("13\n(0,4p)", "TV1\nĐoàn", "Trả lời câu hỏi thực nghiệm cốt lõi: tiền xử lý MobileSAM đơn điểm có giúp tăng F1 không? Câu trả lời là KHÔNG — trên cả hai họ mô hình, Test Macro F1 đều giảm mạnh khoảng 9,5 đến 10,9 điểm phần trăm (YOLO giảm 0,1087; EfficientNet-B0 giảm 0,0945). Nguyên nhân định lượng nằm ở tỷ lệ fallback 28,54% (Septoria tới 58,17%) và diện tích mask trung bình chỉ 32,85%, khiến nhiều triệu chứng rìa lá bị cắt đen và tạo biên nhân tạo."),
        ("14\n(0,3p)", "TV1\nĐoàn", "Tổng kết lại, nhóm đã hoàn thành trọn vẹn 3 mục tiêu đề tài với quy trình sạch rò rỉ dữ liệu, đối chứng công bằng 6 kịch bản và ứng dụng Demo chạy ổn định. Về hạn chế và hướng phát triển, nhóm đề xuất thử gợi ý đa điểm (grid3) hoặc Grounded-SAM kèm làm mờ nền nhẹ, sinh bounding box bán tự động cho bài toán phát hiện nhiều ổ bệnh, và lượng tử hóa ONNX/TFLite để đưa lên thiết bị di động."),
        ("15\n(0,1p)", "Cả\nnhóm", "Trên đây là toàn bộ phần trình bày của Nhóm 1. Nhóm em xin cảm ơn thầy và các bạn đã lắng nghe, và rất mong nhận được câu hỏi góp ý từ thầy ạ."),
    ]

    _add_table(
        doc,
        ["Slide\n(phút)", "Người\nnói", "Lời thoại gợi ý & ghi chú thao tác"],
        slide_scripts,
        [1.4, 1.4, 14.2],
        [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.JUSTIFY],
        font_sz=9.7, pad_v=52,
    )

    # Part 3: 10 Defense Q&A
    doc.add_page_break()
    _p(doc, "PHẦN 3. BỘ 10 CÂU HỎI PHẢN BIỆN DỰ KIẾN & ĐÁP ÁN CHUẨN (ĐỦ TC1 – TC6)", 13, True, color=NAVY, sb=2, sa=6)
    _p(doc, "Mỗi câu hỏi đều gắn tiêu chí chấm và người phụ trách trả lời chính để nhóm phản xạ tự tin khi thầy hỏi trực tiếp:",
       10.8, italic=True, color=MUTED, sa=6)

    qas = [
        ("1\n[TC2]", "TV2\nBảo",
         "Vì sao nhóm bỏ cách chia train/valid/test gốc của Kaggle và phải kiểm tra MD5 + dHash?",
         "Vì 2 lý do định lượng: (1) Tập valid gốc chỉ có 300 ảnh (2,12%, trung bình 20 ảnh/lớp) gây nhiễu khi chọn siêu tham số; (2) Kiểm toán MD5 phát hiện rò rỉ nghiêm trọng — cả 295 mã MD5 của valid gốc đều trùng test gốc, và 193 ảnh valid / 486 ảnh test trùng train gốc. Nhóm lọc 582 ảnh mâu thuẫn nhãn + 2.685 bản sao trùng rồi chia Group-Aware Stratified 70/15/15 theo 1.173 cụm dHash để đạt 0 rò rỉ xuyên tập."),
        ("2\n[TC2]", "TV2\nBảo",
         "Dữ liệu lệch lớp 7,85 lần thì nhóm xử lý thế nào? Vì sao dùng trọng số căn bậc hai thay vì balanced?",
         "Nhóm kết hợp 3 giải pháp: (1) Chia phân tầng để giữ tỷ lệ 15 lớp đều ở 3 tập; (2) Áp dụng Weighted Cross-Entropy tính duy nhất từ tập Train; (3) Đánh giá bằng Macro F1. Với trọng số balanced chuẩn, lớp ít nhất Stem Fly nhận hệ số tới 4,2283 (dễ làm gradient dao động mạnh trên mạng sâu), còn căn bậc hai làm mượt đưa về 1,8608 (Yellow Rust 0,6631) nên hội tụ ổn định mà Stem Fly vẫn đạt F1 = 0,7843 trên Test."),
        ("3\n[TC2]", "TV2\nBảo",
         "Học không giám sát (PCA, t-SNE, K-Means) trong đề tài đóng vai trò gì, có phải làm cho có không?",
         "Không hề làm rời rạc. Kết quả GĐ 2 tạo ra 4 quyết định đầu vào trực tiếp cho GĐ 3–9: (1) Chốt Macro F1 + class_weight từ độ lệch 7,85×; (2) Phát hiện sắc độ Hue phân biệt rỉ sắt (54°–72°) và Healthy (69°) nên chốt Augmentation giữ màu (hue = 0,02); (3) Xuất features_pca.npz (1.285 chiều, giữ 95,01% phương sai) làm đầu vào cho 5-Fold CV SVM/LightGBM/RF; (4) Tìm trước 3 cặp bệnh chồng lấn (Leaf Blight–Tan Spot 15,39%, Aphid–Mite 15,10%) và kiểm chứng lại đúng trên Confusion Matrix Test."),
        ("4\n[TC3]", "TV3\nTuấn",
         "Vì sao không dùng Faster R-CNN hay YOLOv11 Detection mà chuyển sang YOLO-cls và EfficientNet-B0?",
         "Vì tập dữ liệu Kaggle chỉ có nhãn lớp toàn ảnh (classification), không có bounding box hay segmentation mask. Dùng Detection đòi hỏi gán nhãn thủ công hơn 10.000 ảnh, nằm ngoài phạm vi thời gian đồ án. Hướng A chuyển đúng sang nhánh phân loại YOLO11s-cls + EfficientNet-B0 và tận dụng MobileSAM (class-agnostic) ở khâu tiền xử lý."),
        ("5\n[TC3]", "TV3\nTuấn",
         "Ở bản đề xuất ghi imgsz 256/320 khi tuned, sao code thực tế vẫn giữ 224×224?",
         "Vì ở GĐ 1 toàn bộ 10.887 ảnh đã được resize offline về 224×224 RGB để giảm dung lượng 94,41% và tăng tốc I/O. Phóng to ảnh đã nén 224 lên 256/320 không bổ sung thêm chi tiết bệnh học mà chỉ tốn thêm VRAM và thời gian huấn luyện. Nhóm đã ghi nhận minh bạch thay đổi này đúng theo code đã chạy trong Bảng 3.2 báo cáo."),
        ("6\n[TC4]", "TV1\nĐoàn",
         "Vì sao nhóm chọn Macro F1 làm thước đo chính và KHÔNG dùng IoU?",
         "Macro F1 tính F1 riêng cho từng lớp rồi lấy trung bình đều 15 lớp, nên ngăn mô hình gian lận điểm bằng cách chỉ học tốt lớp đông ảnh (Yellow Rust gấp 7,85× Stem Fly), đồng thời ép Recall cao để không bỏ sót bệnh. IoU chỉ áp dụng cho bài toán có nhãn khung bao hoặc mặt nạ chuẩn (Detection / Segmentation) để đo diện tích chồng lấn; bộ dữ liệu này không có bbox/mask ground-truth (kể cả cho bước SAM) nên không tính được IoU."),
        ("7\n[TC4]", "TV1\nĐoàn",
         "Nhóm có bị chọn mô hình theo kết quả tập Test (test leakage) không?",
         "Tuyệt đối không. Cả GĐ 7 và GĐ 8 không hề nạp tập Test. GĐ 9 khóa quy tắc chọn Champion theo Val Macro F1 TRƯỚC khi mở tập Test: effnet_tuned_orig thắng ở Val (0,8633) rồi mới mở Test (1.638 ảnh) đúng 1 lần duy nhất để lập Bảng 4.1. Thứ hạng trên Test nhất quán hoàn toàn với Val (Test Macro F1 = 0,8323)."),
        ("8\n[TC5]", "TV1\nĐoàn",
         "Kết quả SAM làm tụt F1 gần 10% như vậy có phải đề tài thất bại không?",
         "Không, đây là phát hiện thực nghiệm có giá trị khoa học cao. Mục tiêu của đối chứng nhánh ảnh gốc và ảnh SAM là KIỂM CHỨNG định lượng xem SAM có giúp ích không, chứ không ép giả định lúc nào cũng thắng. Nhóm chỉ rõ nguyên nhân từ số liệu GĐ 6: fallback 28,54% (Septoria 58,17%) + mask TB chỉ 32,85% làm cắt mất triệu chứng rìa lá (minh họa trực quan ngay trên Demo Tan Spot) và tạo biên đen nhân tạo. Đây là cơ sở vững chắc để đề xuất grid3 / Grounded-SAM."),
        ("9\n[TC5]", "TV4\nNghĩa",
         "Nếu triển khai thực tế trên điện thoại thì chọn EfficientNet-B0 hay YOLO11s-cls?",
         "Phụ thuộc ưu tiên: EfficientNet-B0 Tuned nhỉnh hơn về độ chính xác (+0,0176 Test Macro F1, +1,83% Accuracy) phù hợp chẩn đoán tĩnh cần độ tin cậy tối đa. YOLO11s-cls Tuned nhanh gấp ~2,4 lần (6,29 ms vs 15,26 ms/ảnh) rất phù hợp quét thời gian thực trên thiết bị biên. Ngoài ra cả hai đều chỉ ~4,0–5,5 triệu tham số nên dễ lượng tử hóa ONNX/TFLite."),
        ("10\n[TC6]", "TV1\nĐoàn",
         "Thầy muốn kiểm tra tính tái lập: clone repo về có chạy lại ra đúng số liệu được không?",
         "Được ạ. Repo khóa RANDOM_SEED = 42 tập trung trong src/config.py và src/seed.py, mọi đường dẫn dùng biến tự động nhận diện Local/Colab. Chỉ cần cài môi trường bằng setup_local.ps1 (hoặc pip install -r requirements.txt), đặt bộ dữ liệu gốc vào data/, rồi chạy python run_pipeline.py --stage all và --stage A (hoặc mở colab/DoAn_TTNT_AutoTrain.ipynb bấm Run all) là tái lập lại đầy đủ bảng CSV, biểu đồ PNG và trọng số mô hình."),
    ]

    _add_table(
        doc,
        ["Câu\n[TC]", "Trả lời\nchính", "Câu hỏi phản biện dự kiến", "Ý trả lời chuẩn (kèm số liệu thực tế)"],
        qas,
        [1.1, 1.4, 5.0, 9.5],
        [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.JUSTIFY],
        font_sz=9.5, pad_v=55,
    )

    OUT_SCRIPT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_SCRIPT))
    print(f"Saved Script & Q&A Doc: {OUT_SCRIPT} ({OUT_SCRIPT.stat().st_size / 1e3:.1f} KB)")


def build_eval_doc():
    doc = _setup_doc()
    _p(doc, "ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH", 11.5, False, align=WD_ALIGN_PARAGRAPH.CENTER, sa=1)
    _p(doc, "TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN – KHOA VẬT LÝ – VẬT LÝ KỸ THUẬT", 11.5, True, align=WD_ALIGN_PARAGRAPH.CENTER, sa=2)
    _p(doc, "Môn học: Trí tuệ nhân tạo (PET10117)  •  GVHD: TS. Bùi Đức Thanh", 10.5, italic=True, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, sa=10)
    _p(doc, "PHIẾU ĐÁNH GIÁ MỨC ĐỘ ĐÓNG GÓP THÀNH VIÊN CUỐI KỲ", 15.5, True, color=NAVY, align=WD_ALIGN_PARAGRAPH.CENTER, sa=3)
    _p(doc, "Đề tài: Nhận diện và phân loại bệnh cây lúa mì ứng dụng tiền xử lý SAM kết hợp YOLO-cls và mạng CNN",
       11.0, False, True, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, sa=3)
    _p(doc, "Nhóm thực hiện: Nhóm thứ nhất (Nhóm 1)   •   Ngày đánh giá: ____ / 12 / 2026", 11.0, True, align=WD_ALIGN_PARAGRAPH.CENTER, sa=10)

    _p(doc, "1. Bảng tổng hợp đầu việc đã bàn giao theo bản phân công", 12.5, True, color=NAVY, sa=4)
    _add_table(
        doc,
        ["STT", "Họ và tên", "MSSV", "Vai trò", "Đầu ra chính đã bàn giao"],
        [
            ["1", "Lê Minh Đoàn", "23130105", "Trưởng nhóm,\nĐánh giá & Báo cáo", "Kế hoạch, đánh giá Test (GĐ 9, Bảng 4.1), chọn champion theo Val F1, ma trận nhầm lẫn, hoàn thiện báo cáo Word & slide."],
            ["2", "Cù Khắc Thiên Bảo", "23130005", "Dữ liệu (EDA) &\nTích hợp SAM", "Làm sạch MD5/dHash, chia tập 70/15/15 (metadata.csv), EDA & học không giám sát (PCA, t-SNE/UMAP, K-Means), MobileSAM (GĐ 6)."],
            ["3", "Lê Đức Tuấn", "23130060", "Mô hình 1\n(YOLO-cls)", "Huấn luyện và tối ưu YOLO11s-cls (Baseline gốc, Tuned gốc, Tuned SAM), biểu đồ loss/acc, log & trọng số tốt nhất (GĐ 7)."],
            ["4", "Nguyễn Tấn Nghĩa", "23130173", "Mô hình 2 (CNN)\n& Demo", "Huấn luyện và tối ưu EfficientNet-B0 2 pha (Baseline/Tuned, gốc/SAM, GĐ 8), đóng gói Demo Gradio (src/app_demo.py) & ảnh Demo."],
        ],
        [0.9, 3.0, 2.0, 2.9, 8.2],
        [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.JUSTIFY],
        font_sz=9.8,
    )

    _p(doc, "2. Bảng chấm điểm đóng góp cuối kỳ (Thang 10 điểm / tiêu chí; Tổng tỷ trọng = 100%)", 12.5, True, color=NAVY, sb=6, sa=4)
    _p(doc, "Hướng dẫn: Nhóm họp thống nhất điền điểm thực tế vào các ô trống (hoặc từng thành viên nộp bản đánh giá chéo "
            "trên hệ thống Moodle theo đúng quy định của giảng viên). Gợi ý nếu 4 người hoàn thành đều: mỗi thành viên 25%.",
       10.5, italic=True, color=MUTED, sa=5)

    _add_table(
        doc,
        ["Thành viên\n(MSSV)", "Tiến độ\n(25%)", "Chất lượng\n(30%)", "Phối hợp\n(20%)", "Thuyết trình\n& Demo (25%)", "Tổng điểm\n(/10)", "Tỷ lệ\nđóng góp (%)", "Ký tên\nxác nhận"],
        [
            ["Lê Minh Đoàn\n(23130105)", "", "", "", "", "", "___ %", ""],
            ["Cù Khắc Thiên Bảo\n(23130005)", "", "", "", "", "", "___ %", ""],
            ["Lê Đức Tuấn\n(23130060)", "", "", "", "", "", "___ %", ""],
            ["Nguyễn Tấn Nghĩa\n(23130173)", "", "", "", "", "", "___ %", ""],
        ],
        [3.2, 1.7, 1.9, 1.7, 2.1, 1.8, 2.2, 2.4],
        [WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 7,
        font_sz=9.8, pad_v=110,
    )

    _p(doc, "3. Nhận xét & Xếp loại mức độ hoàn thành của nhóm", 12.5, True, color=NAVY, sb=6, sa=4)
    _p(doc, "• Mức A (Xuất sắc, 9,0–10,0): Hoàn thành đúng/sớm hạn, sản phẩm chạy tốt, số liệu chính xác, hỗ trợ đồng đội tích cực.", 10.5, sa=2)
    _p(doc, "• Mức B (Tốt, 7,5–8,9): Hoàn thành đầy đủ phần việc được giao, chất lượng đạt yêu cầu, phối hợp tốt.", 10.5, sa=2)
    _p(doc, "• Mức C (Đạt, 5,5–7,4): Hoàn thành cơ bản nhưng còn trễ hạn hoặc cần chỉnh sửa lại nhiều lần.", 10.5, sa=2)
    _p(doc, "• Mức D (Chưa đạt, < 5,5): Không hoàn thành phần việc, thiếu trách nhiệm với nhóm.", 10.5, sa=8)

    _p(doc, "Ghi chú thêm / Đề xuất điều chỉnh điểm (nếu có):", 11, True, sa=3)
    _p(doc, "...........................................................................................................................................................................", 10.5, color=MUTED, sa=6)
    _p(doc, "...........................................................................................................................................................................", 10.5, color=MUTED, sa=14)

    p_sig = doc.add_table(rows=1, cols=2)
    p_sig.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_widths(p_sig, [8.5, 8.5])
    c_l, c_r = p_sig.rows[0].cells[0], p_sig.rows[0].cells[1]
    for c in (c_l, c_r):
        tcPr = c._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/><w:right w:val="none"/></w:tcBorders>'))
    pl = c_l.paragraphs[0]; pl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_font(pl.add_run("Xác nhận của Giảng viên hướng dẫn\n\n\n\nTS. Bùi Đức Thanh"), size=11, bold=True)
    pr = c_r.paragraphs[0]; pr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_font(pr.add_run("TP. Hồ Chí Minh, ngày ___ tháng 12 năm 2026\nĐại diện nhóm (Trưởng nhóm)\n\n\nLê Minh Đoàn"), size=11, bold=True)

    OUT_EVAL.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_EVAL))
    print(f"Saved Peer Eval Doc: {OUT_EVAL} ({OUT_EVAL.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    build_script_doc()
    build_eval_doc()
