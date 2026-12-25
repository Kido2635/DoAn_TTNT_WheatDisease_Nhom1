"""
Giai đoạn 6 (Hướng A — TV2 Cù Khắc Thiên Bảo): Tách nền bằng SAM.

Với mỗi ảnh 224x224 trong `metadata.csv`, chạy SAM (mặc định MobileSAM qua `ultralytics`)
với điểm prompt ở giữa ảnh, giữ vùng lá/bông lúa mì và thay nền bằng màu đen.
Ảnh mà mặt nạ quá nhỏ (< --min-area) hoặc gần như phủ kín ảnh (> --max-area) được
giữ nguyên ảnh gốc và ghi `fallback = 1` để báo cáo tỷ lệ SAM thất bại.

Có thể chạy lại nhiều lần: ảnh đã có ở `images_224_sam/` sẽ được bỏ qua.

Chạy từ thư mục gốc dự án:
    python -m src.stage06_sam_background
    python -m src.stage06_sam_background --model sam2.1_b.pt --points grid3
    python -m src.stage06_sam_background --limit 50        # chạy thử nhanh
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import (
    CANONICAL_CLASSES,
    FIGURES_DIR,
    IMAGES_224_DIR,
    IMAGES_224_SAM_DIR,
    METADATA_CSV,
    RANDOM_SEED,
    SAM_LOG_CSV,
    STAGE6_REPORT_JSON,
    configure_utf8_stdio,
    ensure_dirs,
)
from .dl_models import resolve_img_path

POINT_PRESETS: dict[str, list[list[int]]] = {
    # Toạ độ (x, y) trên ảnh 224x224
    "center": [[112, 112]],
    "grid3": [[112, 112], [112, 70], [112, 154]],
}


def _sam_mask(model, img_np, points: list[list[int]], device: str):
    """Trả về mặt nạ bool (H, W) là hợp của mọi mặt nạ SAM sinh ra từ các điểm prompt."""
    import numpy as np

    res = model.predict(
        source=img_np,
        points=points,
        labels=[1] * len(points),
        device="0" if device == "cuda" else device,
        verbose=False,
    )
    if not res or res[0].masks is None:
        return None
    masks = res[0].masks.data.cpu().numpy().astype(bool)  # (N, H, W)
    if masks.ndim == 2:
        masks = masks[None]
    union = np.any(masks, axis=0)
    if union.shape != img_np.shape[:2]:
        from PIL import Image

        union = np.array(
            Image.fromarray(union.astype("uint8") * 255).resize(
                (img_np.shape[1], img_np.shape[0]), Image.NEAREST
            )
        ) > 0
    return union


def _plot_before_after(df_log, out_png: Path, n_per_class: int = 1) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rows = []
    for cls in CANONICAL_CLASSES:
        sub = df_log[(df_log["label_name"] == cls) & (df_log["fallback"] == 0)]
        if len(sub) == 0:
            sub = df_log[df_log["label_name"] == cls]
        if len(sub) == 0:
            continue
        rows.append(sub.sample(n=min(n_per_class, len(sub)), random_state=RANDOM_SEED).iloc[0])
    if not rows:
        return

    n = len(rows)
    ncols = 5
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows * 2, ncols, figsize=(ncols * 2.4, nrows * 2 * 2.5))
    axes = axes.reshape(nrows * 2, ncols)
    for ax in axes.ravel():
        ax.axis("off")
    for k, r in enumerate(rows):
        i, j = divmod(k, ncols)
        axes[2 * i, j].imshow(Image.open(r["orig_file"]))
        axes[2 * i, j].set_title(f"{r['label_name']}\n(gốc)", fontsize=8)
        axes[2 * i + 1, j].imshow(Image.open(r["sam_file"]))
        axes[2 * i + 1, j].set_title(f"SAM, mask={r['mask_area_ratio']:.0%}", fontsize=8)
    fig.suptitle("Ảnh gốc và ảnh sau khi SAM tách nền (mỗi lớp 1 mẫu)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_stage6(
    model_name: str,
    points_preset: str,
    min_area: float,
    max_area: float,
    device_pref: str,
    limit: int | None,
) -> None:
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from ultralytics import SAM

    ensure_dirs()
    IMAGES_224_SAM_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if (device_pref in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
    points = POINT_PRESETS[points_preset]

    df = pd.read_csv(METADATA_CSV)
    if limit:
        # Lấy đều các lớp để chạy thử
        df = df.sample(frac=1.0, random_state=RANDOM_SEED).groupby("label_id").head(max(1, limit // 15))
    print(f"[GĐ 6] SAM={model_name} | points={points_preset} | device={device} | ảnh={len(df):,}")

    model = SAM(model_name)
    old_log = pd.read_csv(SAM_LOG_CSV) if SAM_LOG_CSV.exists() else None
    done = set(old_log["resized_path"]) if old_log is not None else set()

    records = []
    t0 = time.time()
    for k, row in enumerate(df.itertuples(index=False), 1):
        src = resolve_img_path(row.resized_path, IMAGES_224_DIR)
        dst = resolve_img_path(row.resized_path, IMAGES_224_SAM_DIR)
        if dst.exists() and row.resized_path in done:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        img = np.array(Image.open(src).convert("RGB"))
        mask = _sam_mask(model, img, points, device)
        area = float(mask.mean()) if mask is not None else 0.0
        fallback = int(mask is None or area < min_area or area > max_area)
        out = img if fallback else (img * mask[..., None]).astype("uint8")
        Image.fromarray(out).save(dst, quality=95)
        records.append(
            {
                "resized_path": row.resized_path,
                "label_id": int(row.label_id),
                "label_name": row.label_name,
                "split": row.split,
                "mask_area_ratio": round(area, 4),
                "fallback": fallback,
                "orig_file": str(src),
                "sam_file": str(dst),
            }
        )
        if k % 500 == 0:
            print(f"  {k:,}/{len(df):,} ảnh | {time.time() - t0:.0f}s", flush=True)

    df_new = pd.DataFrame(records)
    df_log = pd.concat([old_log, df_new], ignore_index=True) if old_log is not None else df_new
    df_log = df_log.drop_duplicates("resized_path", keep="last")
    df_log.to_csv(SAM_LOG_CSV, index=False, encoding="utf-8-sig")

    per_class = (
        df_log.groupby("label_name")
        .agg(n=("fallback", "size"), fallback_rate=("fallback", "mean"), mean_mask_area=("mask_area_ratio", "mean"))
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )
    report = {
        "sam_model": model_name,
        "points_preset": points_preset,
        "points_xy_224": points,
        "min_area": min_area,
        "max_area": max_area,
        "background": "black (pixel = 0)",
        "n_images": int(len(df_log)),
        "fallback_rate_overall": round(float(df_log["fallback"].mean()), 4),
        "mean_mask_area_ratio": round(float(df_log["mask_area_ratio"].mean()), 4),
        "per_class": per_class,
        "elapsed_sec_this_run": round(time.time() - t0, 1),
        "is_smoke_test": bool(limit),
    }
    STAGE6_REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot_before_after(df_log, FIGURES_DIR / "06_sam_before_after.png")
    print(
        f"[GĐ 6 XONG] {len(df_log):,} ảnh | fallback={report['fallback_rate_overall']:.1%} | "
        f"mask trung bình={report['mean_mask_area_ratio']:.1%} -> {IMAGES_224_SAM_DIR}"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GĐ 6: Tách nền SAM cho toàn bộ ảnh 224x224.")
    p.add_argument("--model", default="mobile_sam.pt", help="mobile_sam.pt | sam_b.pt | sam2.1_b.pt ...")
    p.add_argument("--points", choices=list(POINT_PRESETS), default="center")
    p.add_argument("--min-area", type=float, default=0.05, help="Mặt nạ nhỏ hơn tỷ lệ này -> giữ ảnh gốc.")
    p.add_argument("--max-area", type=float, default=0.97, help="Mặt nạ lớn hơn tỷ lệ này -> giữ ảnh gốc.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--limit", type=int, default=None, help="Chỉ xử lý ~N ảnh (chạy thử).")
    return p


def main() -> int:
    configure_utf8_stdio()
    a = build_parser().parse_args()
    run_stage6(a.model, a.points, a.min_area, a.max_area, a.device, a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
