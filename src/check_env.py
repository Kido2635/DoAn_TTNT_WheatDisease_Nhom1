"""
Kiểm tra nhanh môi trường Local: đường dẫn cấu hình, dữ liệu gốc 15 lớp, gói Python và GPU CUDA/MPS.

Chạy từ thư mục gốc dự án:
    python -m src.check_env
    python -m src.check_env --strict
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
import platform
import sys
from pathlib import Path

from .config import (
    IGNORED_DIR_NAMES,
    RAW_DATA_DIR,
    VALID_IMAGE_EXTENSIONS,
    configure_utf8_stdio,
    print_config,
)

CORE_PACKAGES: list[tuple[str, str]] = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("PIL", "pillow"),
    ("sklearn", "scikit-learn"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("tqdm", "tqdm"),
    ("joblib", "joblib"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("umap", "umap-learn"),
    ("lightgbm", "lightgbm"),
]

OPTIONAL_PACKAGES: list[tuple[str, str]] = [
    ("timm", "timm"),
    ("ipykernel", "ipykernel"),
    ("jupyterlab", "jupyterlab"),
]


def _is_ignored(parts: tuple[str, ...]) -> bool:
    for part in parts:
        if part in IGNORED_DIR_NAMES or part.startswith("."):
            return True
    return False


def inspect_raw_dataset(raw_dir: Path) -> tuple[bool, dict[str, dict[str, int]], int]:
    """Đếm số lớp và số ảnh hợp lệ theo từng split gốc trong `RAW_DATA_DIR`."""
    if not raw_dir.exists():
        return False, {}, 0

    split_stats: dict[str, dict[str, int]] = {}
    total_images = 0
    for split_name in ("train", "valid", "test"):
        split_dir = raw_dir / split_name
        if not split_dir.is_dir():
            split_stats[split_name] = {"classes": 0, "images": 0}
            continue

        class_dirs = [
            d for d in split_dir.iterdir()
            if d.is_dir() and not _is_ignored((d.name,))
        ]
        img_count = 0
        for file_path in split_dir.rglob("*"):
            if not file_path.is_file():
                continue
            rel_parts = file_path.relative_to(split_dir).parts
            if _is_ignored(rel_parts):
                continue
            if file_path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
                img_count += 1

        split_stats[split_name] = {"classes": len(class_dirs), "images": img_count}
        total_images += img_count

    return True, split_stats, total_images


def get_package_version(import_name: str, dist_name: str) -> str | None:
    """Trả về phiên bản gói nếu đã cài đặt, hoặc None nếu thiếu."""
    if importlib.util.find_spec(import_name) is None:
        return None
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        try:
            mod = __import__(import_name)
            return str(getattr(mod, "__version__", "installed"))
        except Exception:
            return "installed"


def inspect_pytorch_gpu() -> bool:
    """Kiểm tra PyTorch CUDA/MPS và chạy smoke test tensor trên GPU nếu khả dụng."""
    if importlib.util.find_spec("torch") is None:
        print("PyTorch            : MISSING (chưa cài đặt)")
        return False

    import torch

    print(f"PyTorch            : {torch.__version__} (CUDA built={torch.version.cuda})")
    cuda_ok = torch.cuda.is_available()
    mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    print(f"CUDA available     : {cuda_ok}")
    print(f"MPS available      : {mps_ok}")

    if not cuda_ok:
        return True

    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    print(f"GPU Device [0]     : {gpu_name} ({vram_gb:.2f} GB VRAM, sm_{props.major}{props.minor})")

    try:
        val = (torch.ones(4, device="cuda") + 1).sum().item()
        print(f"CUDA Smoke Test    : PASS (sum={val:.1f})")
        return True
    except RuntimeError as exc:
        print(f"CUDA Smoke Test    : FAIL ({exc})")
        print(
            "Gợi ý sửa GPU RTX 50-series (Blackwell sm_120): cài PyTorch bản cu128 trở lên:\n"
            "  pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128"
        )
        return False


def main() -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Kiểm tra môi trường Local cho đồ án Wheat Plant Diseases.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Trả về exit code 1 nếu thiếu bất kỳ gói cốt lõi nào hoặc CUDA smoke test lỗi.",
    )
    args = parser.parse_args()

    print_config()
    print(f"Python             : {platform.python_version()} ({sys.executable})")
    print(f"OS / CPU           : {platform.platform()} | CPU cores={os.cpu_count()}")

    print("\n--- KIỂM TRA DỮ LIỆU GỐC ---")
    raw_exists, split_stats, total_images = inspect_raw_dataset(RAW_DATA_DIR)
    if not raw_exists:
        print(f"[ERROR] Không tìm thấy RAW_DATA_DIR: {RAW_DATA_DIR}")
    else:
        parts = [
            f"{sp}: {st['images']:,} ảnh ({st['classes']} lớp)"
            for sp, st in split_stats.items()
        ]
        print(f"Tổng ảnh gốc quét được: {total_images:,} | " + " | ".join(parts))

    print("\n--- KIỂM TRA THƯ VIỆN PYTHON ---")
    missing_core: list[str] = []
    for imp_name, dist_name in CORE_PACKAGES:
        ver = get_package_version(imp_name, dist_name)
        status = ver if ver is not None else "MISSING"
        print(f"  {dist_name:<15} : {status}")
        if ver is None:
            missing_core.append(dist_name)

    print("\n--- THƯ VIỆN BỔ SUNG / NOTEBOOK ---")
    for imp_name, dist_name in OPTIONAL_PACKAGES:
        ver = get_package_version(imp_name, dist_name)
        print(f"  {dist_name:<15} : {ver if ver is not None else 'MISSING'}")

    print("\n--- KIỂM TRA PYTORCH & GPU ---")
    gpu_ok = inspect_pytorch_gpu()

    if not raw_exists:
        return 1
    if args.strict and (missing_core or not gpu_ok):
        if missing_core:
            print(f"\n[STRICT FAIL] Thiếu các gói cốt lõi: {', '.join(missing_core)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
