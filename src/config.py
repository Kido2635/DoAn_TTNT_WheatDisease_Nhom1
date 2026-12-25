"""
Cấu hình trung tâm (Single Source of Truth) cho đồ án Wheat Plant Diseases.

- Tự động nhận diện môi trường chạy: Google Colab (sau khi mount Google Drive)
  hoặc máy cục bộ Windows (`G:\\My Drive\\1_HK_VII\\AI\\AI_Project`).
- Có thể ghi đè đường dẫn gốc bằng biến môi trường `WHEAT_PROJECT_ROOT`.
- Khóa toàn bộ đường dẫn đầu vào/đầu ra theo Pipeline Contract trong `docs/Blueprint.md`
  và các hằng số toàn cục (`RANDOM_SEED = 42`, `IMAGE_SIZE = (224, 224)`, `70/15/15`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def configure_utf8_stdio() -> None:
    """Bảo đảm stdout/stderr dùng UTF-8 trên Windows console để tránh UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def resolve_project_root() -> Path:
    """Tự động xác định thư mục gốc dự án trên Colab, Local hoặc qua biến môi trường."""
    env_root = os.environ.get("WHEAT_PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()

    colab_candidate = Path("/content/drive/MyDrive/1_HK_VII/AI/AI_Project")
    if colab_candidate.exists():
        return colab_candidate

    # Nếu đang chạy trên Google Colab nhưng chưa mount Google Drive
    if os.path.exists("/content"):
        return colab_candidate

    # Máy cục bộ: đi ngược 1 cấp từ `src/config.py` -> PROJECT_ROOT
    return Path(__file__).resolve().parent.parent


def resolve_raw_data_dir(project_root: Path) -> Path:
    """Xác định thư mục dữ liệu gốc (ưu tiên `WHEAT_RAW_DATA_DIR`, rồi `data/`, dự phòng `archive/data/`)."""
    env_raw = os.environ.get("WHEAT_RAW_DATA_DIR")
    if env_raw:
        return Path(env_raw).resolve()

    primary = project_root / "data"
    if primary.exists():
        return primary

    legacy = project_root / "archive" / "data"
    if legacy.exists():
        return legacy

    return primary


# =============================================================================
# 1. ĐƯỜNG DẪN THƯ MỤC CHUẨN
# =============================================================================
PROJECT_ROOT: Path = resolve_project_root()

# Dữ liệu gốc thực tế (CHỈ ĐỌC - tuyệt đối không chỉnh sửa)
RAW_DATA_DIR: Path = resolve_raw_data_dir(PROJECT_ROOT)

# Mã nguồn & kiểm thử
SRC_DIR: Path = PROJECT_ROOT / "src"
NOTEBOOKS_DIR: Path = SRC_DIR / "notebooks"
TESTS_DIR: Path = PROJECT_ROOT / "tests"

# Dữ liệu sau tiền xử lý (sinh ra ở Giai đoạn 1)
# Trên Colab nên giải nén images_224.tar ra ổ /content (nhanh hơn Drive) rồi đặt
# biến môi trường WHEAT_DATA_PROCESSED_DIR trỏ tới đó.
PROCESSED_DATA_DIR: Path = (
    Path(os.environ["WHEAT_DATA_PROCESSED_DIR"]).resolve()
    if os.environ.get("WHEAT_DATA_PROCESSED_DIR")
    else PROJECT_ROOT / "data_processed"
)
IMAGES_224_DIR: Path = PROCESSED_DATA_DIR / "images_224"
IMAGES_224_TAR: Path = PROCESSED_DATA_DIR / "images_224.tar"
METADATA_CSV: Path = PROCESSED_DATA_DIR / "metadata.csv"
LABEL_MAPPING_JSON: Path = PROCESSED_DATA_DIR / "label_mapping.json"

# Thư mục đầu ra thực nghiệm (đồng bộ qua Google Drive)
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"
FEATURES_DIR: Path = OUTPUTS_DIR / "features"
MODELS_DIR: Path = OUTPUTS_DIR / "models"

# Tài liệu quản lý & báo cáo
DOCS_DIR: Path = PROJECT_ROOT / "docs"
REPORT_DIR: Path = DOCS_DIR / "report"

# =============================================================================
# 2. HỢP ĐỒNG TỆP GIAO TIẾP GIỮA CÁC GIAI ĐOẠN (PIPELINE CONTRACT)
# =============================================================================
# Giai đoạn 1 -> Giai đoạn 2, 4, 5
CLEANING_SUMMARY_CSV: Path = TABLES_DIR / "01_cleaning_summary.csv"
SPLIT_SUMMARY_CSV: Path = TABLES_DIR / "01_split_summary.csv"
ORIGINAL_VS_NEW_SPLIT_CSV: Path = TABLES_DIR / "01_original_vs_new_split.csv"
REMOVED_FILES_LOG_CSV: Path = TABLES_DIR / "01_removed_files_log.csv"
STAGE1_REPORT_JSON: Path = TABLES_DIR / "01_stage1_report.json"

# Giai đoạn 2 -> Giai đoạn 3, 4, 5
FEATURES_RAW_NPZ: Path = FEATURES_DIR / "features_raw.npz"
FEATURES_PCA_NPZ: Path = FEATURES_DIR / "features_pca.npz"
UNSUPERVISED_DECISIONS_JSON: Path = TABLES_DIR / "02_design_decisions.json"
STAGE2_REPORT_JSON: Path = TABLES_DIR / "02_stage2_report.json"

# Giai đoạn 3 -> Giai đoạn 4, 5
ML_EXPERIMENT_LOG_CSV: Path = TABLES_DIR / "ml_experiment_log.csv"
BEST_CLASSICAL_ML_PATH: Path = MODELS_DIR / "best_classical_ml.joblib"
STAGE3_REPORT_JSON: Path = TABLES_DIR / "03_stage3_report.json"

# Giai đoạn 4 -> Giai đoạn 5
DL_EXPERIMENT_LOG_CSV: Path = TABLES_DIR / "dl_experiment_log.csv"
BEST_DL_MODEL_PATH: Path = MODELS_DIR / "best_dl_model.pth"
STAGE4_REPORT_JSON: Path = TABLES_DIR / "04_stage4_report.json"

# Giai đoạn 5 -> Giai đoạn 6
FINAL_TEST_COMPARISON_CSV: Path = TABLES_DIR / "final_test_comparison.csv"
PER_CLASS_METRICS_CSV: Path = TABLES_DIR / "per_class_metrics.csv"
STAGE5_REPORT_JSON: Path = TABLES_DIR / "05_stage5_report.json"

# -----------------------------------------------------------------------------
# HƯỚNG A (bản phân công đã nộp): SAM tách nền + YOLO-cls + EfficientNet-B0
# -----------------------------------------------------------------------------
# GĐ 6 (TV2 Bảo): SAM tách nền -> GĐ 7, 8, 9
IMAGES_224_SAM_DIR: Path = PROCESSED_DATA_DIR / "images_224_sam"
SAM_LOG_CSV: Path = TABLES_DIR / "06_sam_log.csv"
STAGE6_REPORT_JSON: Path = TABLES_DIR / "06_stage6_report.json"

# GĐ 7 (TV3 Tuấn): YOLO-cls
YOLO_DATASETS_DIR: Path = PROCESSED_DATA_DIR / "yolo_cls"
YOLO_RUNS_DIR: Path = OUTPUTS_DIR / "yolo_runs"
YOLO_EXPERIMENT_LOG_CSV: Path = TABLES_DIR / "07_yolo_experiment_log.csv"

# GĐ 8 (TV4 Nghĩa): CNN đối chứng EfficientNet-B0
CNN_EXPERIMENT_LOG_CSV: Path = TABLES_DIR / "08_cnn_experiment_log.csv"

# GĐ 9 (TV1 Đoàn): Đánh giá tập Test -> Bảng 4.1 của bản phân công
TABLE41_CSV: Path = TABLES_DIR / "09_bang41_test_comparison.csv"
PER_CLASS_A_CSV: Path = TABLES_DIR / "09_per_class_best.csv"
STAGE9_REPORT_JSON: Path = TABLES_DIR / "09_stage9_report.json"


def images_dir_for(variant: str) -> Path:
    """Thư mục ảnh theo nhánh dữ liệu: 'orig' (ảnh gốc 224) hoặc 'sam' (đã tách nền)."""
    if variant == "orig":
        return IMAGES_224_DIR
    if variant == "sam":
        return IMAGES_224_SAM_DIR
    raise ValueError(f"variant không hợp lệ: {variant!r} (chỉ 'orig' hoặc 'sam')")


# =============================================================================
# 3. HẰNG SỐ KỸ THUẬT CỐ ĐỊNH (GUARDRAILS)
# =============================================================================
RANDOM_SEED: int = 42
IMAGE_SIZE: tuple[int, int] = (224, 224)
NUM_CLASSES: int = 15

# 15 tên lớp chuẩn theo thứ tự bảng chữ cái -> ánh xạ cố định label_id 0..14
CANONICAL_CLASSES: tuple[str, ...] = (
    "Aphid",
    "Black Rust",
    "Blast",
    "Brown Rust",
    "Common Root Rot",
    "Fusarium Head Blight",
    "Healthy",
    "Leaf Blight",
    "Mildew",
    "Mite",
    "Septoria",
    "Smut",
    "Stem Fly",
    "Tan Spot",
    "Yellow Rust",
)

# Tỷ lệ Stratified Split chuẩn (bỏ cách chia mặc định valid ~2.1%)
SPLIT_RATIOS: dict[str, float] = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

# Tham số chuẩn hóa ImageNet (dùng thống nhất cho GĐ 2, 4, 5)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Định dạng ảnh hợp lệ & thư mục rác cần loại trừ
VALID_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
)
IGNORED_DIR_NAMES: tuple[str, ...] = (".ipynb_checkpoints", "__MACOSX", ".git")


def ensure_dirs() -> None:
    """Tạo đầy đủ các thư mục đầu ra chuẩn nếu chưa tồn tại."""
    dirs = [
        SRC_DIR,
        NOTEBOOKS_DIR,
        TESTS_DIR,
        PROCESSED_DATA_DIR,
        IMAGES_224_DIR,
        OUTPUTS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        FEATURES_DIR,
        MODELS_DIR,
        DOCS_DIR,
        REPORT_DIR,
    ]
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)


def print_config() -> None:
    """In tóm tắt đường dẫn & trạng thái tồn tại để kiểm chứng đầu mỗi notebook."""
    print("=" * 72)
    print("WHEAT PLANT DISEASES — PROJECT CONFIGURATION")
    print("=" * 72)
    print(f"PROJECT_ROOT       : {PROJECT_ROOT} (exists={PROJECT_ROOT.exists()})")
    print(f"RAW_DATA_DIR       : {RAW_DATA_DIR} (exists={RAW_DATA_DIR.exists()})")
    print(f"IMAGES_224_DIR     : {IMAGES_224_DIR} (exists={IMAGES_224_DIR.exists()})")
    print(f"IMAGES_224_TAR     : {IMAGES_224_TAR} (exists={IMAGES_224_TAR.exists()})")
    print(f"METADATA_CSV       : {METADATA_CSV} (exists={METADATA_CSV.exists()})")
    print(f"FIGURES_DIR        : {FIGURES_DIR} (exists={FIGURES_DIR.exists()})")
    print(f"TABLES_DIR         : {TABLES_DIR} (exists={TABLES_DIR.exists()})")
    print(f"FEATURES_DIR       : {FEATURES_DIR} (exists={FEATURES_DIR.exists()})")
    print(f"MODELS_DIR         : {MODELS_DIR} (exists={MODELS_DIR.exists()})")
    print(f"RANDOM_SEED        : {RANDOM_SEED}")
    print(f"IMAGE_SIZE         : {IMAGE_SIZE}")
    print(f"NUM_CLASSES        : {NUM_CLASSES}")
    print(f"SPLIT_RATIOS       : {SPLIT_RATIOS}")
    print("=" * 72)
