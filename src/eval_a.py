"""
Tiện ích dùng chung cho hướng A (GĐ 6–9): dựng bộ dữ liệu dạng thư mục cho YOLO-cls,
suy luận thống nhất cho YOLO-cls (.pt) và CNN torchvision (.pth), tính độ đo macro.

Mọi mô hình đều được chấm bằng CÙNG một hàm `macro_metrics` trên CÙNG danh sách ảnh,
nên Bảng 4.1 so sánh công bằng giữa YOLO-cls và EfficientNet-B0.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any

from .config import CANONICAL_CLASSES, YOLO_DATASETS_DIR, images_dir_for
from .dl_models import resolve_img_path


def class_dir_name(label_id: int) -> str:
    """Tên thư mục lớp cho YOLO-cls: '00_aphid' ... '14_yellow_rust'.

    Ultralytics đánh chỉ số lớp theo thứ tự chữ cái của tên thư mục, nên tiền tố số
    bảo đảm chỉ số YOLO trùng với `label_id` trong `metadata.csv`.
    """
    name = CANONICAL_CLASSES[label_id].lower().replace(" ", "_")
    return f"{label_id:02d}_{name}"


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_yolo_dataset(df_meta, variant: str, out_name: str | None = None) -> Path:
    """Dựng `yolo_cls/<out_name or variant>/{train,val,test}/<NN_class>/*.jpg` (hard link nếu được)."""
    root = YOLO_DATASETS_DIR / (out_name or variant)
    img_root = images_dir_for(variant)
    missing = 0
    for row in df_meta.itertuples(index=False):
        src = resolve_img_path(row.resized_path, img_root)
        if not src.exists():
            missing += 1
            continue
        dst = root / row.split / class_dir_name(int(row.label_id)) / src.name
        _link_or_copy(src, dst)
    if missing:
        raise FileNotFoundError(
            f"Thiếu {missing} ảnh trong {img_root}. Với variant='sam' hãy chạy xong GĐ 6 trước."
        )
    return root


def smoke_subset(df_meta):
    """Chạy thử: chỉ giữ ảnh mà GĐ 6 đã tách nền xong, để nhánh 'sam' không thiếu ảnh."""
    from .config import IMAGES_224_SAM_DIR

    ok = df_meta["resized_path"].map(lambda p: resolve_img_path(p, IMAGES_224_SAM_DIR).exists())
    if not ok.any():
        raise FileNotFoundError("Chạy thử cần GĐ 6 xử lý trước vài trăm ảnh: python -m src.stage06_sam_background --limit 450")
    return df_meta[ok]


def macro_metrics(y_true, y_pred, prefix: str) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    return {
        f"{prefix}_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        f"{prefix}_macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        f"{prefix}_macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        f"{prefix}_macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        f"{prefix}_weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
    }


def image_paths(df_split, variant: str) -> list[Path]:
    img_root = images_dir_for(variant)
    return [resolve_img_path(p, img_root) for p in df_split["resized_path"].tolist()]


# -----------------------------------------------------------------------------
# Suy luận YOLO-cls
# -----------------------------------------------------------------------------
def predict_yolo(weights: Path, paths: list[Path], device: str, batch: int = 64) -> tuple[Any, Any]:
    """Trả về (pred_ids, probs[N, C]) theo thứ tự `paths`."""
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(str(weights))
    _check_yolo_names(model)
    probs_all = []
    for i in range(0, len(paths), batch):
        chunk = [str(p) for p in paths[i : i + batch]]
        res = model.predict(source=chunk, imgsz=224, device=yolo_device(device), verbose=False, batch=len(chunk))
        probs_all.extend(r.probs.data.cpu().numpy() for r in res)
    probs = np.stack(probs_all)
    return probs.argmax(1), probs


def _check_yolo_names(model) -> None:
    names = model.names
    for i in range(len(CANONICAL_CLASSES)):
        assert names[i] == class_dir_name(i), f"Lệch thứ tự lớp YOLO: {names[i]} != {class_dir_name(i)}"


def latency_yolo_ms(weights: Path, paths: list[Path], device: str, n: int = 100) -> float:
    """Độ trễ suy luận 1 ảnh/lần (ms), đã warmup, gồm cả tiền xử lý của Ultralytics."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    for p in paths[:10]:
        model.predict(source=str(p), imgsz=224, device=yolo_device(device), verbose=False)
    _sync(device)
    t0 = time.perf_counter()
    sample = paths[:n]
    for p in sample:
        model.predict(source=str(p), imgsz=224, device=yolo_device(device), verbose=False)
    _sync(device)
    return round((time.perf_counter() - t0) * 1000 / max(1, len(sample)), 3)


# -----------------------------------------------------------------------------
# Suy luận CNN torchvision (.pth do GĐ 4/8 lưu)
# -----------------------------------------------------------------------------
def predict_torch(ckpt_path: Path, paths: list[Path], device: str, batch: int = 64) -> tuple[Any, Any]:
    import numpy as np
    import torch
    from PIL import Image

    from .dl_models import build_transforms, load_dl_checkpoint

    dev = torch.device(device)
    model, _ = load_dl_checkpoint(ckpt_path, dev)
    _, eval_tf = build_transforms()
    probs_all = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            x = torch.stack([eval_tf(Image.open(p).convert("RGB")) for p in paths[i : i + batch]]).to(dev)
            with torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
                logits = model(x)
            probs_all.append(torch.softmax(logits.float(), 1).cpu().numpy())
    probs = np.concatenate(probs_all)
    return probs.argmax(1), probs


def latency_torch_ms(ckpt_path: Path, paths: list[Path], device: str, n: int = 100) -> float:
    """Độ trễ 1 ảnh/lần (ms), gồm đọc ảnh + chuẩn hoá + forward, để so công bằng với YOLO."""
    import torch
    from PIL import Image

    from .dl_models import build_transforms, load_dl_checkpoint

    dev = torch.device(device)
    model, _ = load_dl_checkpoint(ckpt_path, dev)
    _, eval_tf = build_transforms()

    def once(p):
        x = eval_tf(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
            model(x)

    for p in paths[:10]:
        once(p)
    _sync(device)
    t0 = time.perf_counter()
    sample = paths[:n]
    for p in sample:
        once(p)
    _sync(device)
    return round((time.perf_counter() - t0) * 1000 / max(1, len(sample)), 3)


def _sync(device: str) -> None:
    if str(device).startswith("cuda") or str(device) == "0":
        import torch

        torch.cuda.synchronize()


def yolo_device(device: str) -> str:
    """Ultralytics nhận '0' cho GPU đầu tiên thay vì 'cuda'."""
    return "0" if device == "cuda" else device


def pick_device(pref: str = "auto") -> str:
    import torch

    if pref == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if pref == "cuda":
        raise RuntimeError("Đã chọn --device cuda nhưng không có GPU CUDA.")
    return "cpu"
