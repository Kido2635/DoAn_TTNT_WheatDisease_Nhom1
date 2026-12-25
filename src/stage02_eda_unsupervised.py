"""
Giai đoạn 2 (CLI Local): EDA định lượng, trích xuất đặc trưng ResNet50 đóng băng,
giảm chiều PCA / t-SNE / UMAP, phân cụm K-Means và xuất 4 Quyết định thiết kế.

Chạy từ thư mục gốc dự án:
    python -m src.stage02_eda_unsupervised
    python -m src.stage02_eda_unsupervised --batch-size 128 --num-workers 4 --device auto
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path

from .config import (
    FEATURES_PCA_NPZ,
    FEATURES_RAW_NPZ,
    FIGURES_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGES_224_DIR,
    IMAGES_224_TAR,
    LABEL_MAPPING_JSON,
    METADATA_CSV,
    NUM_CLASSES,
    PROJECT_ROOT,
    RANDOM_SEED,
    STAGE2_REPORT_JSON,
    TABLES_DIR,
    UNSUPERVISED_DECISIONS_JSON,
    configure_utf8_stdio,
    ensure_dirs,
    print_config,
)

try:
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:
    _TorchDataset = object


def resolve_img_path(resized_rel_path: str, img_root: Path = IMAGES_224_DIR) -> Path:
    """Chuyển đường dẫn tương đối trong metadata.csv thành đường dẫn tuyệt đối trên ổ đĩa."""
    rel_parts = Path(resized_rel_path).parts[-2:]
    return img_root / Path(*rel_parts)


class WheatImageDataset(_TorchDataset):
    """Dataset PyTorch đặt ở top-level để tương thích DataLoader multiprocessing trên Windows."""

    def __init__(self, rel_paths: list[str], labels, transform, img_root: Path = IMAGES_224_DIR):
        self.paths = [resolve_img_path(p, img_root) for p in rel_paths]
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        from PIL import Image

        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        return self.transform(img), int(self.labels[idx])


def _ensure_images_224_ready() -> None:
    """Giải nén images_224.tar nếu thư mục images_224/ chưa có ảnh."""
    has_imgs = IMAGES_224_DIR.exists() and any(IMAGES_224_DIR.rglob("*.jpg"))
    if has_imgs:
        return
    if not IMAGES_224_TAR.exists():
        raise FileNotFoundError(
            f"Không tìm thấy ảnh trong {IMAGES_224_DIR} hoặc tệp {IMAGES_224_TAR}. Hãy chạy Giai đoạn 1 trước!"
        )
    print(f"Đang giải nén {IMAGES_224_TAR.name} vào {IMAGES_224_DIR} ...")
    t0 = time.time()
    IMAGES_224_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(IMAGES_224_TAR, "r") as tar:
        if sys.version_info >= (3, 12):
            tar.extractall(path=IMAGES_224_DIR, filter="data")
        else:
            tar.extractall(path=IMAGES_224_DIR)
    print(f"Giải nén hoàn tất trong {time.time() - t0:.1f}s")


def run_stage2(batch_size: int, num_workers: int, device_pref: str) -> None:
    """Thực thi trọn vẹn Giai đoạn 2 ở chế độ headless CLI."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import torch
    import torch.nn as nn
    import umap
    from matplotlib.colors import rgb_to_hsv
    from PIL import Image
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader
    from torchvision import models, transforms
    from tqdm import tqdm

    from .seed import seed_everything

    ensure_dirs()
    seed_everything(RANDOM_SEED)
    print_config()

    if device_pref == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if device_pref == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Đã chọn --device cuda nhưng PyTorch không phát hiện CUDA GPU.")
        device = torch.device(device_pref)

    print(f"DEVICE             : {device}")
    if device.type == "cuda":
        print(f"GPU Name           : {torch.cuda.get_device_name(0)}")
    print(f"Batch / Workers    : {batch_size} / {num_workers}")

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.labelsize"] = 10

    _ensure_images_224_ready()
    assert METADATA_CSV.exists(), f"Thiếu {METADATA_CSV}. Hãy chạy xong GĐ 1 trước!"
    assert LABEL_MAPPING_JSON.exists(), f"Thiếu {LABEL_MAPPING_JSON}. Hãy chạy xong GĐ 1 trước!"

    df_meta = pd.read_csv(METADATA_CSV)
    label_mapping = json.loads(LABEL_MAPPING_JSON.read_text(encoding="utf-8"))
    id_to_label = {int(k): v for k, v in label_mapping["id_to_label"].items()}
    class_names = [id_to_label[i] for i in range(NUM_CLASSES)]

    assert len(df_meta) > 0 and df_meta["label_id"].nunique() == NUM_CLASSES
    assert set(df_meta["split"].unique()) == {"train", "val", "test"}

    sample_p = resolve_img_path(df_meta.iloc[0]["resized_path"])
    assert sample_p.exists(), f"Không tìm thấy ảnh: {sample_p}"

    df_train = df_meta[df_meta["split"] == "train"].reset_index(drop=True)
    df_val = df_meta[df_meta["split"] == "val"].reset_index(drop=True)
    df_test = df_meta[df_meta["split"] == "test"].reset_index(drop=True)

    print(f"\nTổng số ảnh sạch : {len(df_meta):,}")
    print(f"  Train          : {len(df_train):,} ({100 * len(df_train) / len(df_meta):.2f}%)")
    print(f"  Validation     : {len(df_val):,} ({100 * len(df_val) / len(df_meta):.2f}%)")
    print(f"  Test (LOCKED)  : {len(df_test):,} ({100 * len(df_test) / len(df_meta):.2f}%)")

    # -------------------------------------------------------------------------
    # 1. EDA: Phân bố 15 lớp & Kích thước ảnh gốc (Train only)
    # -------------------------------------------------------------------------
    pivot_cls = (
        df_meta.pivot_table(
            index=["label_id", "label_name"], columns="split", values="md5", aggfunc="count", fill_value=0
        )
        .reset_index()
    )
    pivot_cls = pivot_cls[["label_id", "label_name", "train", "val", "test"]]
    pivot_cls["total"] = pivot_cls["train"] + pivot_cls["val"] + pivot_cls["test"]
    pivot_cls["share_pct"] = 100.0 * pivot_cls["total"] / pivot_cls["total"].sum()
    pivot_cls_sorted = pivot_cls.sort_values("total", ascending=True).reset_index(drop=True)

    max_cls_row = pivot_cls.loc[pivot_cls["total"].idxmax()]
    min_cls_row = pivot_cls.loc[pivot_cls["total"].idxmin()]
    imbalance_ratio_all = round(float(max_cls_row["total"] / min_cls_row["total"]), 2)
    imbalance_ratio_train = round(float(pivot_cls["train"].max() / pivot_cls["train"].min()), 2)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1.25, 1.0]})
    colors_bar = [
        "#d62728" if tot < 360 else ("#2ca02c" if name == "Healthy" else "#1f77b4")
        for name, tot in zip(pivot_cls_sorted["label_name"], pivot_cls_sorted["total"])
    ]
    bars = axes[0].barh(
        pivot_cls_sorted["label_name"], pivot_cls_sorted["total"], color=colors_bar, edgecolor="black", linewidth=0.4
    )
    axes[0].set_title(
        f"Phân bố 15 lớp sau làm sạch (N = {len(df_meta):,} | Imbalance Ratio = {imbalance_ratio_all}×)",
        fontweight="bold",
    )
    axes[0].set_xlabel("Số lượng ảnh sạch duy nhất")
    axes[0].set_xlim(0, pivot_cls_sorted["total"].max() * 1.22)
    for bar, tot, pct in zip(bars, pivot_cls_sorted["total"], pivot_cls_sorted["share_pct"]):
        axes[0].text(
            bar.get_width() + 18, bar.get_y() + bar.get_height() / 2, f"{int(tot):,} ({pct:.1f}%)", va="center", fontsize=8.8
        )

    tr_pct = 100.0 * pivot_cls_sorted["train"] / pivot_cls_sorted["total"]
    va_pct = 100.0 * pivot_cls_sorted["val"] / pivot_cls_sorted["total"]
    te_pct = 100.0 * pivot_cls_sorted["test"] / pivot_cls_sorted["total"]

    y_pos = np.arange(len(pivot_cls_sorted))
    axes[1].barh(y_pos, tr_pct, color="#4c72b0", label="Train (~70%)")
    axes[1].barh(y_pos, va_pct, left=tr_pct, color="#dd8452", label="Val (~15%)")
    axes[1].barh(y_pos, te_pct, left=tr_pct + va_pct, color="#55a868", label="Test (~15%)")
    axes[1].axvline(70.0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
    axes[1].axvline(85.0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(y_pos))
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Tỷ lệ phân tập (%)")
    axes[1].set_title("Đối chiếu tỷ lệ Stratified Split (70 / 15 / 15) từng lớp", fontweight="bold")
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True)

    plt.tight_layout()
    fig1_path = FIGURES_DIR / "02_eda_class_distribution.png"
    plt.savefig(fig1_path, bbox_inches="tight")
    plt.close("all")
    print(f"Đã lưu: {fig1_path}")

    df_dim = df_train.copy()
    df_dim["aspect_ratio"] = df_dim["orig_width"] / df_dim["orig_height"]
    df_dim["megapixels"] = (df_dim["orig_width"] * df_dim["orig_height"]) / 1e6

    dim_summary = (
        df_dim.groupby(["label_id", "label_name"])
        .agg(
            n_train=("md5", "count"),
            w_min=("orig_width", "min"),
            w_median=("orig_width", "median"),
            w_max=("orig_width", "max"),
            h_min=("orig_height", "min"),
            h_median=("orig_height", "median"),
            h_max=("orig_height", "max"),
            ar_median=("aspect_ratio", "median"),
            ar_p95=("aspect_ratio", lambda s: float(np.percentile(s, 95))),
            mp_median=("megapixels", "median"),
        )
        .reset_index()
    )
    dim_csv_path = TABLES_DIR / "02_eda_dimensions_by_class.csv"
    dim_summary.round(3).to_csv(dim_csv_path, index=False, encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    axes[0].scatter(df_dim["orig_width"], df_dim["orig_height"], alpha=0.22, s=10, color="#1f77b4")
    axes[0].axvline(224, color="#d62728", linestyle="--", linewidth=1.2, label="Chuẩn đích 224 px")
    axes[0].axhline(224, color="#d62728", linestyle="--", linewidth=1.2)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Chiều rộng gốc orig_width (px, log scale)")
    axes[0].set_ylabel("Chiều cao gốc orig_height (px, log scale)")
    axes[0].set_title(f"Phân bố độ phân giải gốc trên tập Train (N = {len(df_dim):,})", fontweight="bold")
    axes[0].legend()

    order_ar = dim_summary.sort_values("ar_median", ascending=False)["label_name"].tolist()
    sns.boxplot(
        data=df_dim,
        y="label_name",
        x="aspect_ratio",
        order=order_ar,
        ax=axes[1],
        showfliers=False,
        color="#6baed6",
    )
    axes[1].axvline(1.0, color="#d62728", linestyle="--", linewidth=1.2, label="Hình vuông (1:1)")
    axes[1].set_xlabel("Tỷ lệ khung hình (orig_width / orig_height)")
    axes[1].set_ylabel("")
    axes[1].set_title("Phân bố Aspect Ratio theo lớp (ẩn ngoại lai cực đoan)", fontweight="bold")
    axes[1].legend()

    plt.tight_layout()
    fig2_path = FIGURES_DIR / "02_eda_image_dimensions.png"
    plt.savefig(fig2_path, bbox_inches="tight")
    plt.close("all")
    print(f"Đã lưu: {fig2_path} và {dim_csv_path}")

    # -------------------------------------------------------------------------
    # 2. EDA: Pixel stats, màu RGB/HSV & lưới ảnh mẫu 15 lớp
    # -------------------------------------------------------------------------
    per_image_color_rows = []
    hist_bins = np.linspace(0, 256, 65)
    raw_channel_hists = np.zeros((3, 64), dtype=np.int64)

    raw_min = np.full(3, np.inf)
    raw_max = np.full(3, -np.inf)
    raw_sum = np.zeros(3, dtype=np.float64)
    raw_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    norm_min = np.full(3, np.inf)
    norm_max = np.full(3, -np.inf)
    norm_sum = np.zeros(3, dtype=np.float64)
    norm_sq_sum = np.zeros(3, dtype=np.float64)

    mean_vec = np.array(IMAGENET_MEAN, dtype=np.float32)
    std_vec = np.array(IMAGENET_STD, dtype=np.float32)

    for _, row in tqdm(df_train.iterrows(), total=len(df_train), desc="Quét thống kê pixel & RGB/HSV (Train)"):
        img_p = resolve_img_path(row["resized_path"])
        with Image.open(img_p) as im:
            arr_u8 = np.asarray(im, dtype=np.uint8)

        arr_f = arr_u8.astype(np.float32)
        flat_f = arr_f.reshape(-1, 3)
        raw_min = np.minimum(raw_min, flat_f.min(axis=0))
        raw_max = np.maximum(raw_max, flat_f.max(axis=0))
        raw_sum += flat_f.sum(axis=0, dtype=np.float64)
        raw_sq_sum += (flat_f.astype(np.float64) ** 2).sum(axis=0)
        total_pixels += flat_f.shape[0]
        for ch in range(3):
            raw_channel_hists[ch] += np.histogram(arr_u8[:, :, ch], bins=hist_bins)[0]

        arr_01 = arr_f / 255.0
        arr_norm = (arr_01 - mean_vec) / std_vec
        flat_n = arr_norm.reshape(-1, 3)
        norm_min = np.minimum(norm_min, flat_n.min(axis=0))
        norm_max = np.maximum(norm_max, flat_n.max(axis=0))
        norm_sum += flat_n.sum(axis=0, dtype=np.float64)
        norm_sq_sum += (flat_n.astype(np.float64) ** 2).sum(axis=0)

        hsv = rgb_to_hsv(arr_01[::2, ::2, :])
        h_rad = hsv[:, :, 0] * 2.0 * np.pi
        sat = hsv[:, :, 1]
        sin_mean = float(np.mean(np.sin(h_rad) * sat))
        cos_mean = float(np.mean(np.cos(h_rad) * sat))
        hue_deg = float((np.degrees(np.arctan2(sin_mean, cos_mean)) + 360.0) % 360.0)

        per_image_color_rows.append(
            {
                "label_id": int(row["label_id"]),
                "label_name": row["label_name"],
                "R_mean": float(arr_01[:, :, 0].mean()),
                "G_mean": float(arr_01[:, :, 1].mean()),
                "B_mean": float(arr_01[:, :, 2].mean()),
                "H_sin": sin_mean,
                "H_cos": cos_mean,
                "H_deg_mean": hue_deg,
                "S_mean": float(sat.mean()),
                "V_mean": float(hsv[:, :, 2].mean()),
            }
        )

    raw_mean = raw_sum / total_pixels
    raw_std = np.sqrt(raw_sq_sum / total_pixels - raw_mean**2)
    norm_mean = norm_sum / total_pixels
    norm_std = np.sqrt(norm_sq_sum / total_pixels - norm_mean**2)

    df_pixel_stats = pd.DataFrame(
        [
            {
                "channel": ch_name,
                "raw_min": round(float(raw_min[i]), 2),
                "raw_max": round(float(raw_max[i]), 2),
                "raw_mean": round(float(raw_mean[i]), 2),
                "raw_std": round(float(raw_std[i]), 2),
                "raw_mean_01": round(float(raw_mean[i] / 255.0), 4),
                "raw_std_01": round(float(raw_std[i] / 255.0), 4),
                "imagenet_norm_min": round(float(norm_min[i]), 3),
                "imagenet_norm_max": round(float(norm_max[i]), 3),
                "imagenet_norm_mean": round(float(norm_mean[i]), 4),
                "imagenet_norm_std": round(float(norm_std[i]), 4),
            }
            for i, ch_name in enumerate(["Red (R)", "Green (G)", "Blue (B)"])
        ]
    )
    pixel_stats_csv = TABLES_DIR / "02_eda_pixel_stats.csv"
    df_pixel_stats.to_csv(pixel_stats_csv, index=False, encoding="utf-8")
    print("\n=== KHOẢNG GIÁ TRỊ PIXEL TRƯỚC & SAU CHUẨN HÓA IMAGENET (TẬP TRAIN) ===")
    print(df_pixel_stats.to_string(index=False))

    bin_centers_u8 = 0.5 * (hist_bins[:-1] + hist_bins[1:])
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    ch_colors = ["#d62728", "#2ca02c", "#1f77b4"]
    ch_labels = ["Red", "Green", "Blue"]

    for ch in range(3):
        density_u8 = raw_channel_hists[ch] / (raw_channel_hists[ch].sum() * (hist_bins[1] - hist_bins[0]))
        axes[0].plot(
            bin_centers_u8,
            density_u8,
            color=ch_colors[ch],
            linewidth=2.0,
            label=f"{ch_labels[ch]} (μ={raw_mean[ch]:.1f}, σ={raw_std[ch]:.1f})",
        )
        axes[0].fill_between(bin_centers_u8, density_u8, color=ch_colors[ch], alpha=0.12)

        bin_centers_norm = ((bin_centers_u8 / 255.0) - IMAGENET_MEAN[ch]) / IMAGENET_STD[ch]
        bin_width_norm = ((hist_bins[1] - hist_bins[0]) / 255.0) / IMAGENET_STD[ch]
        density_norm = raw_channel_hists[ch] / (raw_channel_hists[ch].sum() * bin_width_norm)
        axes[1].plot(
            bin_centers_norm,
            density_norm,
            color=ch_colors[ch],
            linewidth=2.0,
            label=f"{ch_labels[ch]} (μ={norm_mean[ch]:.2f}, σ={norm_std[ch]:.2f})",
        )
        axes[1].fill_between(bin_centers_norm, density_norm, color=ch_colors[ch], alpha=0.12)

    axes[0].set_title("Phân bố giá trị pixel TRƯỚC chuẩn hóa [0, 255]", fontweight="bold")
    axes[0].set_xlabel("Cường độ pixel (uint8)")
    axes[0].set_ylabel("Mật độ xác suất")
    axes[0].legend()

    axes[1].set_title("Phân bố giá trị pixel SAU chuẩn hóa ImageNet (Mean/Std)", fontweight="bold")
    axes[1].set_xlabel("Giá trị pixel chuẩn hóa")
    axes[1].set_ylabel("Mật độ xác suất")
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=0.9, alpha=0.7)
    axes[1].legend()

    plt.tight_layout()
    fig3a_path = FIGURES_DIR / "02_eda_pixel_range.png"
    plt.savefig(fig3a_path, bbox_inches="tight")
    plt.close("all")
    print(f"Đã lưu: {fig3a_path}")

    df_colors = pd.DataFrame(per_image_color_rows)
    color_summary = (
        df_colors.groupby(["label_id", "label_name"])
        .agg(
            R_mean=("R_mean", "mean"),
            G_mean=("G_mean", "mean"),
            B_mean=("B_mean", "mean"),
            H_sin=("H_sin", "mean"),
            H_cos=("H_cos", "mean"),
            S_mean=("S_mean", "mean"),
            V_mean=("V_mean", "mean"),
        )
        .reset_index()
    )
    color_summary["H_deg_mean"] = (
        np.degrees(np.arctan2(color_summary["H_sin"], color_summary["H_cos"])) + 360.0
    ) % 360.0
    color_summary["R_G_ratio"] = color_summary["R_mean"] / np.maximum(color_summary["G_mean"], 1e-6)
    color_summary = color_summary[
        ["label_id", "label_name", "R_mean", "G_mean", "B_mean", "H_deg_mean", "S_mean", "V_mean", "R_G_ratio"]
    ]
    color_csv_path = TABLES_DIR / "02_eda_color_stats_train.csv"
    color_summary.round(4).to_csv(color_csv_path, index=False, encoding="utf-8")

    cs_sorted = color_summary.sort_values("H_deg_mean", ascending=True).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    y_idx = np.arange(len(cs_sorted))
    h_bar = 0.25

    axes[0].barh(y_idx + h_bar, cs_sorted["R_mean"], height=h_bar, color="#d62728", alpha=0.85, label="Red (R)")
    axes[0].barh(y_idx, cs_sorted["G_mean"], height=h_bar, color="#2ca02c", alpha=0.85, label="Green (G)")
    axes[0].barh(y_idx - h_bar, cs_sorted["B_mean"], height=h_bar, color="#1f77b4", alpha=0.85, label="Blue (B)")
    axes[0].set_yticks(y_idx)
    axes[0].set_yticklabels(cs_sorted["label_name"])
    axes[0].set_xlabel("Giá trị trung bình kênh RGB [0, 1]")
    axes[0].set_title("Trung bình kênh màu RGB theo 15 lớp bệnh (Train)", fontweight="bold")
    axes[0].legend()

    axes[1].scatter(
        cs_sorted["H_deg_mean"],
        cs_sorted["S_mean"],
        s=cs_sorted["V_mean"] * 420,
        c=cs_sorted["H_deg_mean"],
        cmap="hsv",
        vmin=0,
        vmax=360,
        edgecolor="black",
        linewidth=0.8,
    )
    for _, r in cs_sorted.iterrows():
        axes[1].annotate(
            r["label_name"],
            (r["H_deg_mean"], r["S_mean"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if r["label_name"] in {"Healthy", "Yellow Rust", "Brown Rust", "Black Rust"} else "normal",
        )
    axes[1].set_xlabel("Sắc độ trung bình Hue (độ, 0°–360°)")
    axes[1].set_ylabel("Độ bão hòa màu Saturation [0, 1]")
    axes[1].set_title("Bản đồ sắc độ HSV 15 lớp (kích thước chấm ∝ độ sáng Value)", fontweight="bold")

    plt.tight_layout()
    fig3b_path = FIGURES_DIR / "02_eda_rgb_hsv_by_class.png"
    plt.savefig(fig3b_path, bbox_inches="tight")
    plt.close("all")
    print(f"Đã lưu: {fig3b_path} và {color_csv_path}")

    fig, axes = plt.subplots(3, 5, figsize=(16, 10))
    for cid, ax in enumerate(axes.flat):
        sub_tr = df_train[df_train["label_id"] == cid]
        row = sub_tr.sample(n=1, random_state=RANDOM_SEED + cid).iloc[0]
        with Image.open(resolve_img_path(row["resized_path"])) as im:
            ax.imshow(im)
        tot_c = int(pivot_cls.loc[pivot_cls["label_id"] == cid, "total"].iloc[0])
        ax.set_title(
            f"[{cid}] {row['label_name']}\nTrain={len(sub_tr)} | Total={tot_c} | Gốc:{int(row['orig_width'])}×{int(row['orig_height'])}",
            fontsize=9,
            fontweight="bold",
        )
        ax.axis("off")

    plt.suptitle("Lưới ảnh mẫu 15 lớp bệnh/sâu hại và lá khỏe lúa mì (224×224 RGB)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig4_path = FIGURES_DIR / "02_eda_sample_grid_15_classes.png"
    plt.savefig(fig4_path, bbox_inches="tight")
    plt.close("all")
    print(f"Đã lưu: {fig4_path}")

    # -------------------------------------------------------------------------
    # 3. Trích xuất đặc trưng 2048-D bằng ResNet50 (IMAGENET1K_V2) đóng băng
    # -------------------------------------------------------------------------
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    backbone.fc = nn.Identity()
    for param in backbone.parameters():
        param.requires_grad = False
    backbone = backbone.to(device)
    backbone.eval()

    @torch.no_grad()
    def extract_split_features(df_split: pd.DataFrame, split_name: str) -> tuple[np.ndarray, np.ndarray]:
        ds = WheatImageDataset(
            rel_paths=df_split["resized_path"].tolist(),
            labels=df_split["label_id"].to_numpy(dtype=np.int64),
            transform=eval_transform,
            img_root=IMAGES_224_DIR,
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
        )
        feats_list = []
        labels_list = []
        for imgs, ys in tqdm(loader, desc=f"Extract ResNet50 ({split_name})"):
            imgs = imgs.to(device, non_blocking=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    feats = backbone(imgs)
            else:
                feats = backbone(imgs)
            feats_list.append(feats.float().cpu().numpy())
            labels_list.append(ys.numpy())

        X = np.concatenate(feats_list, axis=0).astype(np.float32)
        y = np.concatenate(labels_list, axis=0).astype(np.int64)
        return X, y

    t_feat = time.time()
    X_train_raw, y_train = extract_split_features(df_train, "train")
    X_val_raw, y_val = extract_split_features(df_val, "val")
    X_test_raw, y_test = extract_split_features(df_test, "test")

    assert X_train_raw.shape == (len(df_train), 2048)
    assert X_val_raw.shape == (len(df_val), 2048)
    assert X_test_raw.shape == (len(df_test), 2048)
    assert np.isfinite(X_train_raw).all() and np.isfinite(X_val_raw).all() and np.isfinite(X_test_raw).all()

    np.savez_compressed(
        FEATURES_RAW_NPZ,
        X_train=X_train_raw,
        y_train=y_train,
        X_val=X_val_raw,
        y_val=y_val,
        X_test=X_test_raw,
        y_test=y_test,
        md5_train=df_train["md5"].to_numpy(dtype=str),
        md5_val=df_val["md5"].to_numpy(dtype=str),
        md5_test=df_test["md5"].to_numpy(dtype=str),
        backbone=np.array("resnet50_imagenet1k_v2"),
    )
    raw_npz_mb = FEATURES_RAW_NPZ.stat().st_size / (1024 * 1024)
    print(f"\nHoàn tất trích xuất đặc trưng trong {time.time() - t_feat:.1f}s!")
    print(f"X_train_raw: {X_train_raw.shape} | X_val_raw: {X_val_raw.shape} | X_test_raw: {X_test_raw.shape}")
    print(f"Đã lưu {FEATURES_RAW_NPZ} ({raw_npz_mb:.1f} MB)")

    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 4. StandardScaler + PCA (fit strictly on train) & t-SNE / UMAP 2D
    # -------------------------------------------------------------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    pca_full = PCA(n_components=min(X_train_scaled.shape), random_state=RANDOM_SEED)
    X_train_pca_full = pca_full.fit_transform(X_train_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    n_comp_80 = int(np.searchsorted(cum_var, 0.80) + 1)
    n_comp_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    n_comp_95 = int(np.searchsorted(cum_var, 0.95) + 1)
    n_comp_99 = int(np.searchsorted(cum_var, 0.99) + 1)
    var_at_95 = float(cum_var[n_comp_95 - 1])

    X_train_pca = X_train_pca_full[:, :n_comp_95].astype(np.float32)
    X_val_pca = pca_full.transform(X_val_scaled)[:, :n_comp_95].astype(np.float32)
    X_test_pca = pca_full.transform(X_test_scaled)[:, :n_comp_95].astype(np.float32)

    print(
        f"\nPCA từ 2.048 chiều -> giữ 80%: {n_comp_80} | 90%: {n_comp_90} | "
        f"95%: {n_comp_95} ({var_at_95 * 100:.2f}%) | 99%: {n_comp_99}"
    )
    print(f"Kích thước sau PCA 95%: Train={X_train_pca.shape} | Val={X_val_pca.shape} | Test={X_test_pca.shape}")

    np.savez_compressed(
        FEATURES_PCA_NPZ,
        X_train=X_train_pca,
        y_train=y_train,
        X_val=X_val_pca,
        y_val=y_val,
        X_test=X_test_pca,
        y_test=y_test,
        md5_train=df_train["md5"].to_numpy(dtype=str),
        md5_val=df_val["md5"].to_numpy(dtype=str),
        md5_test=df_test["md5"].to_numpy(dtype=str),
        n_components_95=np.array(n_comp_95, dtype=np.int64),
        cumulative_variance_95=np.array(var_at_95, dtype=np.float64),
        explained_variance_ratio=pca_full.explained_variance_ratio_[:n_comp_95].astype(np.float32),
    )
    pca_npz_mb = FEATURES_PCA_NPZ.stat().st_size / (1024 * 1024)
    print(f"Đã lưu {FEATURES_PCA_NPZ} ({pca_npz_mb:.1f} MB)")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))
    x_axis = np.arange(1, len(cum_var) + 1)
    axes[0].plot(x_axis, cum_var * 100.0, color="#1f77b4", linewidth=2.2)
    axes[0].axhline(95.0, color="#d62728", linestyle="--", linewidth=1.3, label="Ngưỡng 95% phương sai")
    axes[0].axvline(n_comp_95, color="#d62728", linestyle=":", linewidth=1.3, label=f"K_95 = {n_comp_95} thành phần")
    axes[0].scatter([n_comp_95], [var_at_95 * 100.0], color="#d62728", s=60, zorder=5)
    axes[0].set_title("PCA — Phương sai tích lũy trên tập Train (ResNet50 2048-D)", fontweight="bold")
    axes[0].set_xlabel("Số thành phần chính (Principal Components)")
    axes[0].set_ylabel("Phương sai tích lũy (%)")
    axes[0].set_xlim(0, len(cum_var))
    axes[0].set_ylim(0, 102)
    axes[0].legend(loc="lower right")

    top_k = 50
    axes[1].bar(np.arange(1, top_k + 1), pca_full.explained_variance_ratio_[:top_k] * 100.0, color="#4c72b0", edgecolor="none")
    axes[1].set_title(
        f"Scree Plot — Top {top_k} thành phần chính đầu tiên (tổng = {cum_var[top_k - 1] * 100:.1f}%)",
        fontweight="bold",
    )
    axes[1].set_xlabel("Thành phần chính thứ i")
    axes[1].set_ylabel("Tỷ lệ phương sai giải thích (%)")

    plt.tight_layout()
    fig5_path = FIGURES_DIR / "02_pca_explained_variance.png"
    plt.savefig(fig5_path, bbox_inches="tight")
    plt.close("all")
    print(f"Đã lưu: {fig5_path}")

    rng = np.random.default_rng(RANDOM_SEED)
    vis_indices = []
    target_per_class = 240
    for cid in range(NUM_CLASSES):
        cls_idx = np.where(y_train == cid)[0]
        if len(cls_idx) <= target_per_class:
            vis_indices.append(cls_idx)
        else:
            vis_indices.append(rng.choice(cls_idx, size=target_per_class, replace=False))
    vis_idx = np.sort(np.concatenate(vis_indices))
    X_vis_pca50 = X_train_pca[vis_idx, :50]
    y_vis = y_train[vis_idx]
    print(f"\nĐang chạy t-SNE & UMAP 2D trên mẫu phân tầng {len(vis_idx):,} ảnh Train (PCA 50-D)...")

    t0 = time.time()
    tsne_2d = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        random_state=RANDOM_SEED,
    ).fit_transform(X_vis_pca50)
    print(f"  Hoàn tất t-SNE trong {time.time() - t0:.1f}s")

    t1 = time.time()
    umap_2d = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric="cosine",
        random_state=RANDOM_SEED,
    ).fit_transform(X_vis_pca50)
    print(f"  Hoàn tất UMAP trong {time.time() - t1:.1f}s")

    palette_15 = sns.color_palette("tab20", 20)[:15]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.8))
    for ax, emb, title in [
        (axes[0], tsne_2d, f"t-SNE 2D (perplexity=30, N={len(vis_idx):,} Train)"),
        (axes[1], umap_2d, f"UMAP 2D (cosine, n_neighbors=15, N={len(vis_idx):,} Train)"),
    ]:
        for cid in range(NUM_CLASSES):
            mask = y_vis == cid
            ax.scatter(
                emb[mask, 0],
                emb[mask, 1],
                s=11,
                alpha=0.68,
                color=palette_15[cid],
                label=f"[{cid}] {class_names[cid]}",
            )
            med_x, med_y = np.median(emb[mask, 0]), np.median(emb[mask, 1])
            ax.text(
                med_x,
                med_y,
                str(cid),
                fontsize=8.5,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=palette_15[cid], lw=1.2, alpha=0.88),
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=5,
        markerscale=2.0,
        frameon=True,
        fontsize=9,
    )
    plt.suptitle("Giảm chiều phi tuyến đặc trưng ResNet50 đóng băng (tô màu theo 15 nhãn thật)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig6_path = FIGURES_DIR / "02_tsne_umap_2d.png"
    plt.savefig(fig6_path, bbox_inches="tight")
    plt.close("all")
    print(f"Đã lưu: {fig6_path}")

    # -------------------------------------------------------------------------
    # 5. K-Means (k=5..25), Elbow/Silhouette & Top cặp bệnh chồng lấn
    # -------------------------------------------------------------------------
    k_values = list(range(5, 26))
    inertias: list[float] = []
    silhouettes: list[float] = []
    kmeans_k15_labels = None
    sil_sample_size = min(3000, len(X_train_pca))

    t_km = time.time()
    for k in tqdm(k_values, desc="Chạy K-Means k=5..25 trên X_train_pca"):
        n_init_k = 10 if k == NUM_CLASSES else 5
        km = KMeans(n_clusters=k, n_init=n_init_k, max_iter=300, random_state=RANDOM_SEED)
        cluster_pred = km.fit_predict(X_train_pca)
        inertias.append(float(km.inertia_))
        sil = float(
            silhouette_score(
                X_train_pca,
                cluster_pred,
                metric="euclidean",
                sample_size=sil_sample_size,
                random_state=RANDOM_SEED,
            )
        )
        silhouettes.append(sil)
        if k == NUM_CLASSES:
            kmeans_k15_labels = cluster_pred

    df_km_sweep = pd.DataFrame({"k": k_values, "inertia": inertias, "silhouette_score": silhouettes})
    km_sweep_csv = TABLES_DIR / "02_kmeans_k5_to_k25.csv"
    df_km_sweep.to_csv(km_sweep_csv, index=False, encoding="utf-8")

    best_sil_row = df_km_sweep.loc[df_km_sweep["silhouette_score"].idxmax()]
    sil_at_15 = float(df_km_sweep.loc[df_km_sweep["k"] == 15, "silhouette_score"].iloc[0])
    print(f"Hoàn tất K-Means sweep trong {time.time() - t_km:.1f}s")
    print(f"Silhouette tốt nhất tại k = {int(best_sil_row['k'])} ({best_sil_row['silhouette_score']:.4f}) | Tại k = 15: {sil_at_15:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    axes[0].plot(k_values, inertias, marker="o", linewidth=2.0, color="#1f77b4")
    axes[0].axvline(15, color="#d62728", linestyle="--", linewidth=1.2, label="k = 15 (số lớp thực tế)")
    axes[0].set_title("K-Means Elbow Curve (Inertia vs k)", fontweight="bold")
    axes[0].set_xlabel("Số cụm k")
    axes[0].set_ylabel("Inertia (Within-Cluster SSE)")
    axes[0].set_xticks(k_values[::2])
    axes[0].legend()

    axes[1].plot(k_values, silhouettes, marker="s", linewidth=2.0, color="#2ca02c")
    axes[1].axvline(15, color="#d62728", linestyle="--", linewidth=1.2, label=f"k = 15 (Sil = {sil_at_15:.4f})")
    axes[1].scatter(
        [best_sil_row["k"]],
        [best_sil_row["silhouette_score"]],
        color="#ff7f0e",
        s=90,
        zorder=5,
        label=f"Best k = {int(best_sil_row['k'])} ({best_sil_row['silhouette_score']:.4f})",
    )
    axes[1].set_title("K-Means Silhouette Score (k = 5..25)", fontweight="bold")
    axes[1].set_xlabel("Số cụm k")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(k_values[::2])
    axes[1].legend()

    plt.tight_layout()
    fig7_path = FIGURES_DIR / "02_kmeans_elbow_silhouette.png"
    plt.savefig(fig7_path, bbox_inches="tight")
    plt.close("all")
    print(f"Đã lưu: {fig7_path}")

    ari_15 = float(adjusted_rand_score(y_train, kmeans_k15_labels))
    nmi_15 = float(normalized_mutual_info_score(y_train, kmeans_k15_labels))

    ct_raw = pd.crosstab(pd.Series(y_train, name="true_label"), pd.Series(kmeans_k15_labels, name="cluster"))
    ct_mat = ct_raw.to_numpy()
    purity_15 = float(ct_mat.max(axis=0).sum() / ct_mat.sum())

    _, col_order = linear_sum_assignment(-ct_mat)
    ct_ordered = ct_mat[:, col_order]
    ct_row_pct = 100.0 * ct_ordered / np.maximum(ct_ordered.sum(axis=1, keepdims=True), 1)

    df_ct_export = pd.DataFrame(
        ct_ordered,
        index=[f"[{i}] {class_names[i]}" for i in range(NUM_CLASSES)],
        columns=[f"C{c}" for c in col_order],
    )
    ct_csv_path = TABLES_DIR / "02_kmeans_k15_crosstab.csv"
    df_ct_export.to_csv(ct_csv_path, encoding="utf-8")

    print("\n=== CHỈ SỐ PHÂN CỤM K-MEANS (k = 15, TẬP TRAIN) ===")
    print(f"  Adjusted Rand Index (ARI)         : {ari_15:.4f}")
    print(f"  Normalized Mutual Info (NMI)      : {nmi_15:.4f}")
    print(f"  Cluster Purity                    : {purity_15:.4f} ({purity_15 * 100:.2f}%)")

    plt.figure(figsize=(13.5, 9.5))
    sns.heatmap(
        ct_row_pct,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        xticklabels=[f"C{c}" for c in col_order],
        yticklabels=[f"[{i}] {class_names[i]}" for i in range(NUM_CLASSES)],
        cbar_kws={"label": "Tỷ lệ ảnh của lớp rơi vào cụm (%)"},
    )
    plt.title(
        f"Ma trận đối chiếu 15 Nhãn thật vs 15 Cụm K-Means (% theo hàng)\n"
        f"ARI = {ari_15:.4f} | NMI = {nmi_15:.4f} | Purity = {purity_15 * 100:.1f}%",
        fontweight="bold",
    )
    plt.xlabel("Cụm K-Means (đã căn chéo Hungarian)")
    plt.ylabel("Nhãn bệnh thực tế")
    plt.tight_layout()
    fig8_path = FIGURES_DIR / "02_kmeans_k15_cluster_vs_label.png"
    plt.savefig(fig8_path, bbox_inches="tight")
    plt.close("all")
    print(f"Đã lưu: {fig8_path} và {ct_csv_path}")

    row_probs = ct_mat / np.maximum(ct_mat.sum(axis=1, keepdims=True), 1e-12)
    row_norms = np.linalg.norm(row_probs, axis=1, keepdims=True)
    cluster_cos_mat = (row_probs @ row_probs.T) / np.maximum(row_norms @ row_norms.T, 1e-12)

    nbrs = NearestNeighbors(n_neighbors=16, metric="cosine", n_jobs=-1).fit(X_train_pca)
    _, knn_idx = nbrs.kneighbors(X_train_pca)
    neighbor_labels = y_train[knn_idx[:, 1:]]

    knn_conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)
    for cid in range(NUM_CLASSES):
        mask = y_train == cid
        neigh_c = neighbor_labels[mask]
        for other in range(NUM_CLASSES):
            knn_conf_mat[cid, other] = float((neigh_c == other).mean())

    pair_rows = []
    for i in range(NUM_CLASSES):
        for j in range(i + 1, NUM_CLASSES):
            knn_sym = 0.5 * (knn_conf_mat[i, j] + knn_conf_mat[j, i])
            k_cos = float(cluster_cos_mat[i, j])
            combined = 0.65 * knn_sym + 0.35 * k_cos
            pair_rows.append(
                {
                    "class_a": class_names[i],
                    "class_b": class_names[j],
                    "pair": f"{class_names[i]} <-> {class_names[j]}",
                    "knn15_a_to_b_pct": round(knn_conf_mat[i, j] * 100.0, 2),
                    "knn15_b_to_a_pct": round(knn_conf_mat[j, i] * 100.0, 2),
                    "knn15_sym_overlap_pct": round(knn_sym * 100.0, 2),
                    "kmeans15_cluster_cosine": round(k_cos, 4),
                    "combined_overlap_score": round(combined, 4),
                }
            )

    df_confused_pairs = (
        pd.DataFrame(pair_rows).sort_values("combined_overlap_score", ascending=False).reset_index(drop=True)
    )
    confused_csv = TABLES_DIR / "02_unsupervised_confused_pairs.csv"
    df_confused_pairs.to_csv(confused_csv, index=False, encoding="utf-8")

    print("\n=== TOP 10 CẶP BỆNH CHỒNG LẤN MẠNH NHẤT TRONG KHÔNG GIAN KHÔNG GIÁM SÁT ===")
    print(df_confused_pairs.head(10).to_string(index=False))

    # -------------------------------------------------------------------------
    # 6. Tính class_weight trên Train & Xuất JSON hợp đồng thiết kế
    # -------------------------------------------------------------------------
    train_counts_series = df_train["label_id"].value_counts().sort_index()
    train_counts = {int(k): int(v) for k, v in train_counts_series.items()}
    n_train_total = len(df_train)

    weights_balanced = {
        cid: round(float(n_train_total / (NUM_CLASSES * train_counts[cid])), 4) for cid in range(NUM_CLASSES)
    }
    raw_sqrt = np.array([np.sqrt(n_train_total / (NUM_CLASSES * train_counts[cid])) for cid in range(NUM_CLASSES)])
    norm_sqrt = raw_sqrt / raw_sqrt.mean()
    weights_sqrt_norm = {cid: round(float(norm_sqrt[cid]), 4) for cid in range(NUM_CLASSES)}

    df_weights = pd.DataFrame(
        [
            {
                "label_id": cid,
                "label_name": class_names[cid],
                "train_count": train_counts[cid],
                "weight_balanced_sklearn": weights_balanced[cid],
                "weight_sqrt_smoothed_dl": weights_sqrt_norm[cid],
            }
            for cid in range(NUM_CLASSES)
        ]
    )
    weights_csv = TABLES_DIR / "02_train_class_weights.csv"
    df_weights.to_csv(weights_csv, index=False, encoding="utf-8")

    top3_pairs = df_confused_pairs.head(3).to_dict(orient="records")
    top5_pairs = df_confused_pairs.head(5).to_dict(orient="records")

    design_decisions = {
        "random_seed": RANDOM_SEED,
        "decision_1_imbalance_and_metric": {
            "imbalance_ratio_all": imbalance_ratio_all,
            "imbalance_ratio_train": imbalance_ratio_train,
            "max_class_all": {"name": str(max_cls_row["label_name"]), "count": int(max_cls_row["total"])},
            "min_class_all": {"name": str(min_cls_row["label_name"]), "count": int(min_cls_row["total"])},
            "primary_metric": "f1_macro",
            "ml_strategy": "class_weight='balanced'",
            "dl_strategy": "Weighted CrossEntropyLoss computed strictly on train split",
            "class_weights_balanced_train": {str(k): v for k, v in weights_balanced.items()},
            "class_weights_sqrt_train": {str(k): v for k, v in weights_sqrt_norm.items()},
        },
        "decision_2_color_preserving_augmentation": {
            "rationale": (
                "Kênh màu RGB và sắc độ Hue (HSV) phân tách rõ giữa các nhóm bệnh rỉ sắt "
                "(Yellow/Brown/Black Rust) và lá khỏe (Healthy). Tuyệt đối không đảo mạnh Hue."
            ),
            "train_augmentation_policy": {
                "RandomHorizontalFlip": {"p": 0.5},
                "RandomVerticalFlip": {"p": 0.3},
                "RandomRotation": {"degrees": 15},
                "RandomResizedCrop": {"size": 224, "scale": [0.8, 1.0]},
                "ColorJitter": {"brightness": 0.15, "contrast": 0.15, "saturation": 0.1, "hue": 0.02},
            },
        },
        "decision_3_pca_features_for_classical_ml": {
            "backbone": "resnet50_imagenet1k_v2_frozen",
            "raw_dim": 2048,
            "pca_n_components_95": n_comp_95,
            "pca_explained_variance_95": round(var_at_95, 6),
            "features_pca_path": "outputs/features/features_pca.npz",
            "fitted_strictly_on": "train",
        },
        "decision_4_unsupervised_hard_pairs_hypothesis": {
            "kmeans_k15_ari": round(ari_15, 4),
            "kmeans_k15_nmi": round(nmi_15, 4),
            "kmeans_k15_purity": round(purity_15, 4),
            "best_silhouette_k": int(best_sil_row["k"]),
            "best_silhouette_score": round(float(best_sil_row["silhouette_score"]), 4),
            "silhouette_at_k15": round(sil_at_15, 4),
            "top3_confused_pairs": top3_pairs,
            "top5_confused_pairs": top5_pairs,
        },
    }
    UNSUPERVISED_DECISIONS_JSON.write_text(
        json.dumps(design_decisions, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    stage2_report = {
        "dataset_counts": {
            "total": int(len(df_meta)),
            "train": int(len(df_train)),
            "val": int(len(df_val)),
            "test": int(len(df_test)),
        },
        "pixel_stats_train": df_pixel_stats.to_dict(orient="records"),
        "pca_milestones": {
            "n_comp_80": n_comp_80,
            "n_comp_90": n_comp_90,
            "n_comp_95": n_comp_95,
            "n_comp_99": n_comp_99,
            "variance_at_n_comp_95": round(var_at_95, 6),
        },
        "kmeans_summary": {
            "k_range": [5, 25],
            "best_silhouette_k": int(best_sil_row["k"]),
            "best_silhouette_score": round(float(best_sil_row["silhouette_score"]), 4),
            "silhouette_at_k15": round(sil_at_15, 4),
            "ari_k15": round(ari_15, 4),
            "nmi_k15": round(nmi_15, 4),
            "purity_k15": round(purity_15, 4),
        },
        "top5_confused_pairs": top5_pairs,
        "rust_and_healthy_color_check": color_summary[
            color_summary["label_name"].isin(["Healthy", "Yellow Rust", "Brown Rust", "Black Rust", "Mildew", "Tan Spot"])
        ]
        .round(4)
        .to_dict(orient="records"),
        "saved_artifacts": {
            "features_raw_npz": str(FEATURES_RAW_NPZ.relative_to(PROJECT_ROOT).as_posix()),
            "features_pca_npz": str(FEATURES_PCA_NPZ.relative_to(PROJECT_ROOT).as_posix()),
            "design_decisions_json": str(UNSUPERVISED_DECISIONS_JSON.relative_to(PROJECT_ROOT).as_posix()),
            "figures": [
                "outputs/figures/02_eda_class_distribution.png",
                "outputs/figures/02_eda_image_dimensions.png",
                "outputs/figures/02_eda_pixel_range.png",
                "outputs/figures/02_eda_rgb_hsv_by_class.png",
                "outputs/figures/02_eda_sample_grid_15_classes.png",
                "outputs/figures/02_pca_explained_variance.png",
                "outputs/figures/02_tsne_umap_2d.png",
                "outputs/figures/02_kmeans_elbow_silhouette.png",
                "outputs/figures/02_kmeans_k15_cluster_vs_label.png",
            ],
        },
        "zero_leakage_checks": {
            "eda_color_and_pixel_on_train_only": True,
            "scaler_and_pca_fitted_on_train_only": True,
            "tsne_umap_kmeans_on_train_only": True,
            "class_weights_computed_on_train_only": True,
        },
    }
    STAGE2_REPORT_JSON.write_text(json.dumps(stage2_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== BẢNG CLASS WEIGHT TÍNH TỪ TẬP TRAIN ===")
    print(df_weights.to_string(index=False))
    print("\n=== TOP 3 CẶP BỆNH CHỒNG LẤN MẠNH NHẤT ===")
    for rank, item in enumerate(top3_pairs, 1):
        print(
            f"  #{rank}: {item['pair']} | kNN-15 overlap = {item['knn15_sym_overlap_pct']:.2f}% "
            f"| KMeans cluster cos = {item['kmeans15_cluster_cosine']:.4f}"
        )
    print(f"\nĐã lưu: {UNSUPERVISED_DECISIONS_JSON}")
    print(f"Đã lưu: {STAGE2_REPORT_JSON}")
    print("HOÀN TẤT GIAI ĐOẠN 2 (EDA & HỌC KHÔNG GIÁM SÁT)!")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GĐ 2: EDA, ResNet50 feature extraction, PCA, t-SNE/UMAP & K-Means.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size trích xuất ResNet50 (mặc định: 128).")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader num_workers (mặc định: 4).")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Thiết bị chạy ResNet50 (mặc định: auto).",
    )
    return parser


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    run_stage2(batch_size=args.batch_size, num_workers=args.num_workers, device_pref=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
