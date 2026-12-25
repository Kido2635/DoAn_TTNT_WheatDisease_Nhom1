# 📦 src/ — Mã Nguồn Dự Án

Tài liệu cài đặt và vận hành chi tiết nằm ở [README.md](../README.md) tại thư mục gốc dự án.

## Các module CLI chạy độc lập (Local)
- `src/config.py`: Cấu hình đường dẫn trung tâm (`resolve_project_root()`, `resolve_raw_data_dir()`) và các hằng số toàn cục (`RANDOM_SEED = 42`, `IMAGE_SIZE = (224, 224)`).
- `src/seed.py`: Khóa seed tái lập cho Python, NumPy và PyTorch.
- `src/check_env.py`: Kiểm tra dữ liệu gốc, thư viện Python và GPU CUDA/MPS (`python -m src.check_env`).
- `src/stage01_data_prep.py`: GĐ 1 CLI — Làm sạch, MD5/dHash, Resize 224×224, chia tập 70/15/15.
- `src/stage02_eda_unsupervised.py`: GĐ 2 CLI — EDA, trích xuất đặc trưng ResNet50, PCA, t-SNE/UMAP, K-Means.
- `src/stage03_classical_ml_cv.py`: GĐ 3 CLI — SVM (RBF), Random Forest, LightGBM với 5-Fold CV.

## Notebooks (`src/notebooks/`)
- `01_data_prep.ipynb`
- `02_eda_unsupervised.ipynb`
- `03_classical_ml_cv.ipynb`
