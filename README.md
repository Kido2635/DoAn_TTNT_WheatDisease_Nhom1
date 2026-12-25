# Nhận diện và Phân loại Bệnh Cây Lúa Mì (SAM + YOLO11s-cls + EfficientNet-B0)

Đồ án cuối kỳ môn **Trí tuệ Nhân tạo (`PET10117`)** — **Nhóm 1**  
**GVHD:** TS. Bùi Đức Thanh

Đề tài xây dựng quy trình nhận diện và phân loại tự động **15 lớp** bệnh, sâu hại và lá khỏe trên cây lúa mì (*Wheat Plant Diseases*), tích hợp bước tiền xử lý tách nền bằng **SAM (MobileSAM)** để đối chứng định lượng với dữ liệu ảnh gốc trên hai họ mô hình phân loại ảnh là **YOLO11s-cls** và **EfficientNet-B0**, kèm ứng dụng Demo tương tác bằng **Gradio**.

---

## 1. Thành viên thực hiện (Nhóm 1)

| Thành viên | MSSV | Vai trò chính |
|---|---|---|
| Lê Minh Đoàn | 23130105 | Trưởng nhóm, Đánh giá mô hình & Hoàn thiện báo cáo |
| Cù Khắc Thiên Bảo | 23130005 | Dữ liệu (EDA, làm sạch, chia tập) & SAM tách nền |
| Lê Đức Tuấn | 23130060 | Mô hình 1 (YOLO11s-cls) |
| Nguyễn Tấn Nghĩa | 23130173 | Mô hình 2 (CNN đối chứng EfficientNet-B0) & Ứng dụng Demo Gradio |

---

## 2. Dữ liệu và đảm bảo chống rò rỉ (Zero Data Leakage)

- **Nguồn dữ liệu:** *Wheat Plant Diseases* (`kushagra3204/wheat-plant-diseases`, 15 lớp).
- **Làm sạch & khử trùng:** `14.154` ảnh gốc → **`10.887` ảnh sạch duy nhất** sau khi loại ảnh xung đột nhãn (`582` ảnh), ảnh trùng `MD5` (`2.685` ảnh) và gom nhóm gần trùng bằng `dHash` (ngưỡng Hamming ≤ 4).
- **Chia tập cố định (`group_aware_stratified_split_70_15_15`, `RANDOM_SEED = 42`):**
  - `train`: `7.611` ảnh (`69,91%`)
  - `val`: `1.638` ảnh (`15,05%`)
  - `test`: `1.638` ảnh (`15,05%`) — phong tỏa hoàn toàn trong quá trình huấn luyện và chọn mô hình, chỉ mở đúng 1 lần ở Giai đoạn 9.
- **Mất cân bằng lớp:** Tỷ lệ mất cân bằng sau làm sạch `imbalance_ratio = 7,85` (nhiều nhất: *Yellow Rust* `1.351` ảnh; ít nhất: *Stem Fly* `172` ảnh), do đó sử dụng **Macro F1** làm độ đo chính để lựa chọn mô hình.
- **Tiền xử lý tách nền SAM (Giai đoạn 6):** Sử dụng `mobile_sam.pt` với điểm gợi ý tâm ảnh `(112, 112)` trên toàn bộ `10.887` ảnh; tỷ lệ fallback toàn cục đạt `28,54%`.

---

## 3. Cấu trúc kho mã nguồn

```text
DoAn_TTNT_WheatDisease_Nhom1/
├── colab/
│   └── DoAn_TTNT_AutoTrain.ipynb           # Notebook chạy tự động trên Google Colab
├── docs/
│   └── report/
│       ├── Bao_cao_DoAn_TTNT.md            # Bản thảo Markdown báo cáo
│       ├── Bao_cao_DoAn_TTNT_capnhathientai.docx  # Báo cáo Word hoàn chỉnh
│       └── scripts/                        # Script dựng Word, Slide PPTX và tài liệu nộp
├── outputs/
│   ├── figures/                            # Biểu đồ EDA, PCA/t-SNE/UMAP, SAM, Learning curves, Confusion Matrix, Demo
│   └── tables/                             # Bảng CSV/JSON thống kê, log huấn luyện và Bảng 4.1
├── src/
│   ├── config.py                           # Cấu hình đường dẫn trung tâm & RANDOM_SEED
│   ├── seed.py                             # Cố định hạt giống ngẫu nhiên
│   ├── check_env.py                        # Kiểm tra môi trường, dữ liệu và GPU
│   ├── dl_models.py                        # Dataset, Transform và kiến trúc mạng CNN
│   ├── eval_a.py                           # Hàm đánh giá và tiện ích dùng chung
│   ├── stage01_data_prep.py                # GĐ 1: Làm sạch, MD5/dHash, resize 224x224, chia tập 70/15/15
│   ├── stage02_eda_unsupervised.py         # GĐ 2: EDA (chỉ train), ResNet50 features, PCA, t-SNE/UMAP, K-Means
│   ├── stage03_classical_ml_cv.py          # GĐ 3: SVM_RBF, Random Forest, LightGBM (5-Fold Stratified CV)
│   ├── stage04_deep_learning_tuning.py     # GĐ 4: Fine-tuning kiến trúc DL đối chứng
│   ├── stage05_test_evaluation_xai.py      # GĐ 5: Đánh giá đối chứng & Grad-CAM XAI
│   ├── stage06_sam_background.py           # GĐ 6: Tách nền bằng MobileSAM
│   ├── stage07_yolo_cls.py                 # GĐ 7: Huấn luyện & tinh chỉnh YOLO11s-cls
│   ├── stage08_cnn_efficientnet.py         # GĐ 8: Huấn luyện & tinh chỉnh EfficientNet-B0
│   ├── stage09_test_eval_a.py              # GĐ 9: Chọn champion theo Val & đánh giá tập Test
│   ├── app_demo.py                         # Ứng dụng Demo Gradio
│   └── notebooks/                          # Notebook GĐ 1–3
├── run_pipeline.py                         # Script điều phối pipeline
├── setup_local.ps1                         # Cài đặt nhanh môi trường trên Windows
├── requirements.txt                        # Danh sách thư viện Python
└── README.md
```

---

## 4. Cài đặt và tái lập thực nghiệm

### Cài đặt môi trường (Windows PowerShell)

```powershell
# Tự động tạo .venv và cài PyTorch CUDA (mặc định cu128) + thư viện
.\setup_local.ps1

# Hoặc với RTX 30/40-series (cu126) / máy chỉ dùng CPU:
.\setup_local.ps1 -CudaTag cu126
.\setup_local.ps1 -CpuOnly
```

### Kiểm tra môi trường

```powershell
.\.venv\Scripts\python.exe -m src.check_env --strict
```

### Chạy huấn luyện và đánh giá (GĐ 6 → GĐ 9)

```powershell
# Chạy trên máy local (GPU NVIDIA)
.\.venv\Scripts\python.exe run_pipeline.py --stage A
```

Hoặc chạy trên **Google Colab** bằng notebook [colab/DoAn_TTNT_AutoTrain.ipynb](colab/DoAn_TTNT_AutoTrain.ipynb).

### Khởi chạy ứng dụng Demo Gradio

```powershell
.\.venv\Scripts\python.exe -m src.app_demo
```

*(Lưu ý: dữ liệu gốc `data/`, dữ liệu đã xử lý `data_processed/` và trọng số `.pt`/`.pth` không đưa lên Git để giữ kho mã nguồn gọn nhẹ.)*

---

## 5. Kết quả thực nghiệm chính (Bảng 4.1 — Tập Test: 1.638 ảnh)

| Kịch bản | Dữ liệu | Val Macro F1 | Test Accuracy | Test Macro F1 | Test Weighted F1 | Độ trễ (ms/ảnh) | Ghi chú |
|---|---|---:|---:|---:|---:|---:|---|
| `yolo_baseline_orig` | Ảnh gốc | 0,7975 | 0,8266 | 0,8048 | 0,8266 | 6,147 | — |
| `yolo_tuned_orig` | Ảnh gốc | 0,8185 | 0,8327 | 0,8147 | 0,8351 | 6,288 | — |
| `yolo_tuned_sam` | Ảnh qua SAM | 0,7360 | 0,7503 | 0,7060 | 0,7465 | 5,918 | — |
| `effnet_baseline_orig` | Ảnh gốc | 0,8365 | 0,8309 | 0,8130 | 0,8330 | 14,675 | — |
| **`effnet_tuned_orig`** | **Ảnh gốc** | **0,8633** | **0,8510** | **0,8323** | **0,8523** | **15,259** | **Mô hình vô địch theo Val** |
| `effnet_tuned_sam` | Ảnh qua SAM | 0,7650 | 0,7643 | 0,7378 | 0,7656 | 14,690 | — |

- Mô hình vô địch được chọn dựa trên **Val Macro F1** trước khi mở tập kiểm tra là **`effnet_tuned_orig`** (`0,8633` trên Val; `0,8323` Macro F1 và `0,8510` Accuracy trên Test).
- Tiền xử lý tách nền bằng MobileSAM với điểm gợi ý tâm đơn giản làm suy giảm hiệu năng trên cả hai họ mô hình (do tỷ lệ fallback `28,54%` và nguy cơ cắt mất vùng bệnh rìa lá hoặc hậu cảnh mang thông tin ngữ cảnh).
- Báo cáo chi tiết xem tại [docs/report/Bao_cao_DoAn_TTNT_capnhathientai.docx](docs/report/Bao_cao_DoAn_TTNT_capnhathientai.docx).
