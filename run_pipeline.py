"""
CLI Runner tổng hợp cho đồ án Wheat Plant Diseases (chạy độc lập local từ đầu).

Ví dụ sử dụng:
    python run_pipeline.py --check-env
    python run_pipeline.py --stage all --fresh
    python run_pipeline.py --stage 1 --skip-tar
    python run_pipeline.py --stage 2 --batch-size 128 --num-workers 4
    python run_pipeline.py --stage 3 --force-retrain
    python run_pipeline.py --stage 4 --device cuda
    python run_pipeline.py --stage 5 --device cuda

Hướng A (bản phân công đã nộp: SAM + YOLO-cls + EfficientNet-B0):
    python run_pipeline.py --stage A            # GĐ 6 -> 7 -> 8 -> 9
    python run_pipeline.py --stage A --smoke    # chạy thử vài phút để kiểm tra khung
    python run_pipeline.py --stage 7 --epochs-scale 0.5
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from src.config import configure_utf8_stdio

PROJECT_ROOT = Path(__file__).resolve().parent


def _run_module(module: str, extra_args: list[str], title: str) -> int:
    print("\n" + "=" * 80)
    print(f"[PIPELINE] {title}")
    print(f"[CMD]      {sys.executable} -m {module} {' '.join(extra_args)}".rstrip())
    print("=" * 80)

    t0 = time.time()
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", module, *extra_args],
        cwd=str(PROJECT_ROOT),
        env=env,
        check=False,
    )
    elapsed = time.time() - t0
    if proc.returncode != 0:
        print(f"\n[ERROR] {title} thất bại với exit code {proc.returncode} sau {elapsed:.1f}s.")
        return proc.returncode
    print(f"\n[OK] {title} hoàn tất trong {elapsed:.1f}s.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chạy pipeline Wheat Plant Diseases độc lập trên máy local qua CLI."
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Chỉ kiểm tra cấu hình, dữ liệu gốc, thư viện và GPU rồi thoát.",
    )
    parser.add_argument(
        "--stage",
        choices=["1", "2", "3", "4", "5", "all", "6", "7", "8", "9", "A"],
        default="all",
        help="1–5: pipeline cũ (all = 1..5). 6–9: hướng A (A = 6..9).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Chạy lại sạch từ đầu (tự bật --force-retrain cho GĐ 3).",
    )

    # Tham số GĐ 1
    parser.add_argument("--workers", type=int, default=None, help="[GĐ 1] Số luồng đọc/resize ảnh.")
    parser.add_argument("--skip-tar", action="store_true", help="[GĐ 1] Bỏ qua đóng gói images_224.tar.")

    # Tham số GĐ 2
    parser.add_argument("--batch-size", type=int, default=None, help="[GĐ 2] Batch size cho ResNet50.")
    parser.add_argument("--num-workers", type=int, default=None, help="[GĐ 2] DataLoader num_workers.")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="[GĐ 2] Thiết bị suy luận ResNet50 (mặc định: auto).",
    )

    # Tham số GĐ 3
    parser.add_argument("--force-retrain", action="store_true", help="[GĐ 3, 4] Bỏ qua checkpoint cũ và train lại.")
    parser.add_argument("--n-iter", type=int, default=None, help="[GĐ 3] Số cấu hình RandomizedSearchCV.")

    # Tham số GĐ 4 & 5
    parser.add_argument("--epochs-a", type=int, default=None, help="[GĐ 4] Số epoch Stage A đóng băng backbone.")
    parser.add_argument("--epochs-b", type=int, default=None, help="[GĐ 4] Số epoch Stage B tối đa.")
    parser.add_argument("--patience", type=int, default=None, help="[GĐ 4] Early stopping patience.")

    # Tham số hướng A (GĐ 6–9)
    parser.add_argument("--smoke", action="store_true", help="[GĐ 6–9] Chạy thử trên ~300 ảnh, ít epoch.")
    parser.add_argument("--epochs-scale", type=float, default=None, help="[GĐ 7–8] Nhân số epoch.")
    parser.add_argument("--yolo-model", default=None, help="[GĐ 7] VD yolo11s-cls.pt, yolov8s-cls.pt.")
    parser.add_argument("--sam-model", default=None, help="[GĐ 6] VD mobile_sam.pt, sam2.1_b.pt.")
    return parser


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()

    if args.check_env:
        return _run_module("src.check_env", [], "KIỂM TRA MÔI TRƯỜNG LOCAL")

    if args.stage == "all":
        stages = ["1", "2", "3", "4", "5"]
    elif args.stage == "A":
        stages = ["6", "7", "8", "9"]
    else:
        stages = [args.stage]
    smoke_lim = ["--limit", "300"] if args.smoke else []
    scale = args.epochs_scale if args.epochs_scale is not None else (0.1 if args.smoke else None)
    scale_args = ["--epochs-scale", str(scale)] if scale is not None else []
    force_args = ["--force"] if (args.force_retrain or args.fresh) else []
    t_all = time.time()

    for st in stages:
        if st == "1":
            s1_args: list[str] = []
            if args.workers is not None:
                s1_args.extend(["--workers", str(args.workers)])
            if args.skip_tar:
                s1_args.append("--skip-tar")
            rc = _run_module("src.stage01_data_prep", s1_args, "GIAI ĐOẠN 1: LÀM SẠCH & CHIA TẬP 70/15/15")
            if rc != 0:
                return rc

        elif st == "2":
            s2_args: list[str] = ["--device", args.device]
            if args.batch_size is not None:
                s2_args.extend(["--batch-size", str(args.batch_size)])
            if args.num_workers is not None:
                s2_args.extend(["--num-workers", str(args.num_workers)])
            rc = _run_module("src.stage02_eda_unsupervised", s2_args, "GIAI ĐOẠN 2: EDA, RESNET50, PCA & K-MEANS")
            if rc != 0:
                return rc

        elif st == "3":
            s3_args: list[str] = []
            if args.force_retrain or args.fresh:
                s3_args.append("--force-retrain")
            if args.n_iter is not None:
                s3_args.extend(["--n-iter", str(args.n_iter)])
            rc = _run_module("src.stage03_classical_ml_cv", s3_args, "GIAI ĐOẠN 3: ML TRUYỀN THỐNG (5-FOLD CV)")
            if rc != 0:
                return rc

        elif st == "4":
            s4_args: list[str] = ["--device", args.device]
            if args.num_workers is not None:
                s4_args.extend(["--num-workers", str(args.num_workers)])
            if args.batch_size is not None:
                s4_args.extend(["--batch-size", str(args.batch_size)])
            if args.epochs_a is not None:
                s4_args.extend(["--epochs-a", str(args.epochs_a)])
            if args.epochs_b is not None:
                s4_args.extend(["--epochs-b", str(args.epochs_b)])
            if args.patience is not None:
                s4_args.extend(["--patience", str(args.patience)])
            if args.force_retrain or args.fresh:
                s4_args.append("--force-retrain")
            rc = _run_module("src.stage04_deep_learning_tuning", s4_args, "GIAI ĐOẠN 4: DEEP LEARNING & TỐI ƯU HÓA")
            if rc != 0:
                return rc

        elif st == "5":
            s5_args: list[str] = ["--device", args.device]
            if args.num_workers is not None:
                s5_args.extend(["--num-workers", str(args.num_workers)])
            if args.batch_size is not None:
                s5_args.extend(["--batch-size", str(args.batch_size)])
            rc = _run_module("src.stage05_test_evaluation_xai", s5_args, "GIAI ĐOẠN 5: ĐÁNH GIÁ TEST & GRAD-CAM XAI")
            if rc != 0:
                return rc

        elif st == "6":
            a6 = ["--device", args.device] + (["--limit", "450"] if args.smoke else [])
            if args.sam_model:
                a6 += ["--model", args.sam_model]
            rc = _run_module("src.stage06_sam_background", a6, "GIAI ĐOẠN 6: SAM TÁCH NỀN (TV2 Bảo)")
            if rc != 0:
                return rc

        elif st == "7":
            a7 = ["--device", args.device, *smoke_lim, *scale_args, *force_args]
            if args.yolo_model:
                a7 += ["--model", args.yolo_model]
            rc = _run_module("src.stage07_yolo_cls", a7, "GIAI ĐOẠN 7: YOLO-CLS (TV3 Tuấn)")
            if rc != 0:
                return rc

        elif st == "8":
            a8 = ["--device", args.device, *smoke_lim, *scale_args, *force_args]
            if args.num_workers is not None:
                a8 += ["--num-workers", str(args.num_workers)]
            rc = _run_module("src.stage08_cnn_efficientnet", a8, "GIAI ĐOẠN 8: EFFICIENTNET-B0 (TV4 Nghĩa)")
            if rc != 0:
                return rc

        elif st == "9":
            a9 = ["--device", args.device] + (["--smoke"] if args.smoke else [])
            rc = _run_module("src.stage09_test_eval_a", a9, "GIAI ĐOẠN 9: ĐÁNH GIÁ TEST & BẢNG 4.1 (TV1 Đoàn)")
            if rc != 0:
                return rc

    print("\n" + "=" * 80)
    print(f"[PIPELINE DONE] Hoàn tất toàn bộ các giai đoạn đã chọn ({', '.join(stages)}) trong {time.time() - t_all:.1f}s!")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
