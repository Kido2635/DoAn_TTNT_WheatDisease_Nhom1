"""
Giai đoạn 7 (Hướng A — TV3 Lê Đức Tuấn): Mô hình 1, YOLO-cls (Ultralytics).

Huấn luyện các kịch bản của Bảng 4.1 (bản phân công đã nộp):
    1. yolo_baseline_orig : cấu hình mặc định, ảnh gốc
    2. yolo_tuned_orig    : cấu hình tối ưu, ảnh gốc
    3. yolo_tuned_sam     : cấu hình tối ưu, ảnh đã tách nền SAM (GĐ 6)
(+ yolo_baseline_sam nếu thêm --all-combos)

Siêu tham số Baseline / Tuned bám Bảng 3.3 của bản phân công. Ảnh đã chuẩn hoá 224x224 ở
GĐ 1 nên imgsz giữ 224 cho cả hai cấu hình (phóng to lên 256/320 không thêm chi tiết).

Chọn mô hình hoàn toàn trên tập val (Macro F1). Tập test KHÔNG được chạm ở đây (GĐ 9 mới mở).
Có thể chạy lại: kịch bản đã xong được bỏ qua, kịch bản dở dang được resume từ last.pt.

Chạy từ thư mục gốc dự án:
    python -m src.stage07_yolo_cls
    python -m src.stage07_yolo_cls --model yolov8s-cls.pt --only yolo_tuned_orig
    python -m src.stage07_yolo_cls --epochs-scale 0.1 --limit 300   # chạy thử nhanh
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from .config import (
    FIGURES_DIR,
    METADATA_CSV,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    TABLES_DIR,
    YOLO_EXPERIMENT_LOG_CSV,
    YOLO_RUNS_DIR,
    YOLO_DATASETS_DIR,
    configure_utf8_stdio,
    ensure_dirs,
)
from .eval_a import (
    build_yolo_dataset,
    image_paths,
    macro_metrics,
    pick_device,
    predict_yolo,
    smoke_subset,
    yolo_device,
)

BASELINE: dict[str, Any] = {
    "epochs": 20,
    "imgsz": 224,
    "batch": 16,
    "optimizer": "SGD",
    "lr0": 0.01,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "cos_lr": False,
    "warmup_epochs": 0,
    "patience": 100,  # thực chất không dừng sớm
    "dropout": 0.0,
}

TUNED: dict[str, Any] = {
    "epochs": 50,
    "imgsz": 224,
    "batch": 32,
    "optimizer": "AdamW",
    "lr0": 1e-3,
    "lrf": 0.01,  # lr cuối = 1e-5
    "weight_decay": 1e-4,
    "cos_lr": True,
    "warmup_epochs": 3,
    "patience": 7,
    "dropout": 0.3,
    "hsv_h": 0.01,  # giữ sắc màu vết bệnh (rỉ sắt vàng/nâu) giống Quyết định 2 của GĐ 2
}

EXPERIMENTS: list[dict[str, Any]] = [
    {"exp_id": "yolo_baseline_orig", "config": "baseline", "variant": "orig", "core": True},
    {"exp_id": "yolo_tuned_orig", "config": "tuned", "variant": "orig", "core": True},
    {"exp_id": "yolo_tuned_sam", "config": "tuned", "variant": "sam", "core": True},
    {"exp_id": "yolo_baseline_sam", "config": "baseline", "variant": "sam", "core": False},
]


def _train_one(exp: dict[str, Any], model_name: str, data_dir: Path, df_val, device: str, workers: int,
               epochs_scale: float, force: bool) -> dict[str, Any]:
    from ultralytics import YOLO

    exp_id = exp["exp_id"]
    final_pt = MODELS_DIR / f"07_{exp_id}.pt"
    summary_json = TABLES_DIR / f"07_ckpt_{exp_id}.json"
    if final_pt.exists() and summary_json.exists() and not force:
        s = json.loads(summary_json.read_text(encoding="utf-8"))
        print(f"[RESUME] {exp_id}: Val Macro F1 = {s['val_macro_f1']:.4f}")
        return s

    hp = dict(BASELINE if exp["config"] == "baseline" else TUNED)
    hp["epochs"] = max(1, round(hp["epochs"] * epochs_scale))
    run_dir = YOLO_RUNS_DIR / exp_id
    last_pt = run_dir / "weights" / "last.pt"

    print("\n" + "=" * 78)
    print(f"YOLO-cls: {exp_id} | model={model_name} | data={exp['variant']} | {hp}")
    print("=" * 78)
    t0 = time.time()
    if last_pt.exists() and not force:
        print(f"[RESUME] Tiếp tục từ {last_pt}")
        try:
            YOLO(str(last_pt)).train(resume=True)
        except Exception as e:  # last.pt của lần chạy đã xong thì ultralytics báo lỗi resume
            print(f"  (không resume được: {e}) -> dùng best.pt hiện có")
    else:
        if force and run_dir.exists():
            shutil.rmtree(run_dir)
        YOLO(model_name).train(
            data=str(data_dir),
            project=str(YOLO_RUNS_DIR),
            name=exp_id,
            exist_ok=True,
            seed=RANDOM_SEED,
            deterministic=True,
            device=yolo_device(device),
            workers=workers,
            plots=True,
            verbose=False,
            **hp,
        )
    train_time = round(time.time() - t0, 1)

    best_pt = run_dir / "weights" / "best.pt"
    assert best_pt.exists(), f"Không thấy {best_pt}"
    shutil.copy2(best_pt, final_pt)

    # Chấm lại trên val bằng hàm chung (macro) để so công bằng với CNN
    import pandas as pd

    y_pred, _ = predict_yolo(final_pt, image_paths(df_val, exp["variant"]), device)
    metrics = macro_metrics(df_val["label_id"].to_numpy(), y_pred, "val")

    res_csv = run_dir / "results.csv"
    epochs_ran = None
    if res_csv.exists():
        hist = pd.read_csv(res_csv)
        hist.columns = [c.strip() for c in hist.columns]
        epochs_ran = int(len(hist))
        hist.to_csv(TABLES_DIR / f"07_history_{exp_id}.csv", index=False)

    summary = {
        "exp_id": exp_id,
        "model_family": "YOLO-cls",
        "base_weights": model_name,
        "config": exp["config"],
        "variant": exp["variant"],
        "hyperparams": hp,
        "epochs_ran": epochs_ran,
        "train_time_sec": train_time,
        "selection_note": "Ultralytics giữ best.pt theo top-1 acc trên val; bảng xếp hạng dùng Val Macro F1.",
        **metrics,
        "checkpoint_path": final_pt.relative_to(PROJECT_ROOT).as_posix() if final_pt.is_relative_to(PROJECT_ROOT) else str(final_pt),
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f">>> {exp_id}: Val Macro F1={metrics['val_macro_f1']:.4f} | Acc={metrics['val_accuracy']:.4f} | {train_time}s")
    return summary


def _plot_curves(exp_ids: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for exp_id in exp_ids:
        f = TABLES_DIR / f"07_history_{exp_id}.csv"
        if not f.exists():
            continue
        h = pd.read_csv(f)
        if "val/loss" in h:
            axes[0].plot(h["epoch"], h["val/loss"], label=f"{exp_id} (val)")
        if "train/loss" in h:
            axes[0].plot(h["epoch"], h["train/loss"], "--", alpha=0.6, label=f"{exp_id} (train)")
        if "metrics/accuracy_top1" in h:
            axes[1].plot(h["epoch"], h["metrics/accuracy_top1"], label=exp_id)
    axes[0].set_title("Loss theo epoch")
    axes[1].set_title("Top-1 accuracy trên val theo epoch")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_yolo_learning_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_stage7(model_name: str, only: list[str] | None, all_combos: bool, device_pref: str, workers: int,
               epochs_scale: float, limit: int | None, force: bool) -> None:
    import pandas as pd

    ensure_dirs()
    YOLO_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device(device_pref)
    df_meta = pd.read_csv(METADATA_CSV)
    if limit:
        df_meta = (
            smoke_subset(df_meta)
            .sample(frac=1.0, random_state=RANDOM_SEED)
            .groupby(["label_id", "split"])
            .head(max(2, limit // 45))
        )

    exps = [e for e in EXPERIMENTS if (e["core"] or all_combos)]
    if only:
        exps = [e for e in EXPERIMENTS if e["exp_id"] in only]
    df_val = df_meta[df_meta["split"] == "val"]
    summaries = []
    for exp in exps:
        out_name = exp["variant"]
        if limit:
            # Chạy thử: tách riêng mọi đầu ra (*_smoke) để không lẫn với lần chạy thật
            exp = {**exp, "exp_id": exp["exp_id"] + "_smoke"}
            out_name = f"{exp['variant']}_smoke"
            if (YOLO_DATASETS_DIR / out_name).exists():
                shutil.rmtree(YOLO_DATASETS_DIR / out_name)
        print(f"[DATA] Dựng thư mục YOLO '{out_name}' ...")
        data_dir = build_yolo_dataset(df_meta, exp["variant"], out_name)
        summaries.append(_train_one(exp, model_name, data_dir, df_val, device, workers, epochs_scale, force))

    df_log = pd.DataFrame([{k: v for k, v in s.items() if k != "hyperparams"} for s in summaries])
    df_log = df_log.sort_values("val_macro_f1", ascending=False)
    out_csv = YOLO_EXPERIMENT_LOG_CSV.with_name(YOLO_EXPERIMENT_LOG_CSV.stem + ("_smoke" if limit else "") + ".csv")
    df_log.to_csv(out_csv, index=False, encoding="utf-8-sig")
    if not limit:
        _plot_curves([s["exp_id"] for s in summaries])
    print("\n[GĐ 7 XONG]\n" + df_log[["exp_id", "val_accuracy", "val_macro_f1", "train_time_sec"]].to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GĐ 7: Huấn luyện YOLO-cls (Baseline/Tuned × ảnh gốc/SAM).")
    p.add_argument("--model", default="yolo11s-cls.pt", help="yolo11s-cls.pt | yolo11n-cls.pt | yolov8s-cls.pt ...")
    p.add_argument("--only", nargs="*", default=None, help="Chỉ chạy các exp_id này.")
    p.add_argument("--all-combos", action="store_true", help="Thêm yolo_baseline_sam.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs-scale", type=float, default=1.0, help="Nhân số epoch (VD 0.1 để chạy thử).")
    p.add_argument("--limit", type=int, default=None, help="Chạy thử trên ~N ảnh, ghi vào thư mục *_smoke.")
    p.add_argument("--force", action="store_true", help="Bỏ kết quả cũ, train lại từ đầu.")
    return p


def main() -> int:
    configure_utf8_stdio()
    a = build_parser().parse_args()
    run_stage7(a.model, a.only, a.all_combos, a.device, a.workers, a.epochs_scale, a.limit, a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
