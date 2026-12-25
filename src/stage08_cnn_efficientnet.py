"""
Giai đoạn 8 (Hướng A — TV4 Nguyễn Tấn Nghĩa): Mô hình 2, CNN đối chứng EfficientNet-B0.

Dùng lại vòng lặp fine-tuning 2 pha của GĐ 4 (`_train_single_experiment`):
    Pha A: đóng băng backbone, chỉ train đầu phân loại (AdamW lr 1e-3)
    Pha B: mở toàn mạng, LR phân tầng (backbone lr_ft, head 5×lr_ft) + CosineAnnealing + Early Stopping
Checkpoint tốt nhất chọn theo Val Macro F1. Tập test KHÔNG được chạm ở đây.

Kịch bản khớp Bảng 4.1 của bản phân công:
    4. effnet_baseline_orig : Baseline, ảnh gốc
    5. effnet_tuned_orig    : Tuned, ảnh gốc
    6. effnet_tuned_sam     : Tuned, ảnh tách nền SAM (GĐ 6)
(+ effnet_baseline_sam nếu thêm --all-combos)

Chạy từ thư mục gốc dự án:
    python -m src.stage08_cnn_efficientnet
    python -m src.stage08_cnn_efficientnet --arch resnet50     # đổi CNN đối chứng
    python -m src.stage08_cnn_efficientnet --limit 300 --epochs-scale 0.1   # chạy thử
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from .config import (
    CNN_EXPERIMENT_LOG_CSV,
    FIGURES_DIR,
    LABEL_MAPPING_JSON,
    METADATA_CSV,
    NUM_CLASSES,
    RANDOM_SEED,
    UNSUPERVISED_DECISIONS_JSON,
    configure_utf8_stdio,
    ensure_dirs,
    images_dir_for,
)
from .eval_a import pick_device, smoke_subset

# Baseline: không trọng số lớp, không label smoothing, ít epoch, không dừng sớm
BASELINE: dict[str, Any] = {
    "lr_ft": 1e-4,
    "weight_decay": 1e-2,
    "dropout": 0.2,
    "label_smoothing": 0.0,
    "class_weights": "uniform",
    "epochs_a": 2,
    "epochs_b": 15,
    "patience": 100,
}

# Tuned: theo Bảng 3.3 của bản phân công (label smoothing 0.1, dropout 0.3, early stopping 7)
TUNED: dict[str, Any] = {
    "lr_ft": 1e-4,
    "weight_decay": 1e-2,
    "dropout": 0.3,
    "label_smoothing": 0.1,
    "class_weights": "sqrt_inverse_freq_train",
    "epochs_a": 3,
    "epochs_b": 40,
    "patience": 7,
}

EXPERIMENTS: list[dict[str, Any]] = [
    {"tag": "baseline_orig", "config": "baseline", "variant": "orig", "core": True},
    {"tag": "tuned_orig", "config": "tuned", "variant": "orig", "core": True},
    {"tag": "tuned_sam", "config": "tuned", "variant": "sam", "core": True},
    {"tag": "baseline_sam", "config": "baseline", "variant": "sam", "core": False},
]

ARCH_SHORT = {"efficientnet_b0": "effnet", "resnet50": "resnet50", "convnext_tiny": "convnext", "mobilenet_v3_large": "mbv3"}


def run_stage8(arch: str, only: list[str] | None, all_combos: bool, device_pref: str, num_workers: int,
               batch_size: int | None, epochs_scale: float, limit: int | None, force: bool) -> None:
    import pandas as pd
    import torch

    from .seed import seed_everything
    from .stage04_deep_learning_tuning import _train_single_experiment

    ensure_dirs()
    seed_everything(RANDOM_SEED)
    device = torch.device(pick_device(device_pref))

    df_meta = pd.read_csv(METADATA_CSV)
    label_mapping = json.loads(LABEL_MAPPING_JSON.read_text(encoding="utf-8"))
    id_to_label = {int(k): v for k, v in label_mapping["id_to_label"].items()}
    class_names = [id_to_label[i] for i in range(NUM_CLASSES)]
    decisions = json.loads(UNSUPERVISED_DECISIONS_JSON.read_text(encoding="utf-8"))
    sqrt_w = decisions["decision_1_imbalance_and_metric"]["class_weights_sqrt_train"]
    weighted = [float(sqrt_w[str(i)]) for i in range(NUM_CLASSES)]
    aug_policy = decisions["decision_2_color_preserving_augmentation"]["train_augmentation_policy"]

    df_train = df_meta[df_meta["split"] == "train"].reset_index(drop=True)
    df_val = df_meta[df_meta["split"] == "val"].reset_index(drop=True)
    if limit:
        df_train, df_val = smoke_subset(df_train), smoke_subset(df_val)
        pick = lambda d, n: (  # noqa: E731
            d.sample(frac=1.0, random_state=RANDOM_SEED).groupby("label_id").head(n).reset_index(drop=True)
        )
        df_train, df_val = pick(df_train, max(2, limit // 15)), pick(df_val, max(1, limit // 60))

    short = ARCH_SHORT.get(arch, arch)
    exps = [e for e in EXPERIMENTS if e["core"] or all_combos]
    if only:
        exps = [e for e in EXPERIMENTS if f"{short}_{e['tag']}" in only]

    summaries = []
    for e in exps:
        hp = dict(BASELINE if e["config"] == "baseline" else TUNED)
        exp_id = f"{short}_{e['tag']}" + ("_smoke" if limit else "")
        cfg = {
            "exp_id": exp_id,
            "round": f"A_{e['config']}_{e['variant']}",
            "arch": arch,
            "lr_ft": hp["lr_ft"],
            "weight_decay": hp["weight_decay"],
            "dropout": hp["dropout"],
            "label_smoothing": hp["label_smoothing"],
        }
        cw = weighted if hp["class_weights"] != "uniform" else [1.0] * NUM_CLASSES
        summary, _ = _train_single_experiment(
            cfg,
            df_train,
            df_val,
            class_names,
            cw,
            aug_policy,
            device,
            num_workers,
            epochs_a=max(1, round(hp["epochs_a"] * epochs_scale)),
            epochs_b=max(1, round(hp["epochs_b"] * epochs_scale)),
            patience=hp["patience"],
            batch_size_override=batch_size,
            force_retrain=force,
            img_root=images_dir_for(e["variant"]),
            ckpt_prefix="08",
        )
        summary.update({"model_family": "CNN", "config": e["config"], "variant": e["variant"],
                        "class_weights": hp["class_weights"]})
        summaries.append(summary)

    df_log = pd.DataFrame(summaries).sort_values("val_macro_f1", ascending=False)
    out_csv = CNN_EXPERIMENT_LOG_CSV.with_name(CNN_EXPERIMENT_LOG_CSV.stem + ("_smoke" if limit else "") + ".csv")
    df_log.to_csv(out_csv, index=False, encoding="utf-8-sig")
    _plot_curves([s["exp_id"] for s in summaries], limit is not None)
    print("\n[GĐ 8 XONG]\n" + df_log[["exp_id", "val_accuracy", "val_macro_f1", "train_time_sec"]].to_string(index=False))


def _plot_curves(exp_ids: list[str], smoke: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .config import TABLES_DIR

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for exp_id in exp_ids:
        f = TABLES_DIR / f"08_ckpt_{exp_id}.json"
        if not f.exists():
            continue
        h = json.loads(f.read_text(encoding="utf-8"))["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["val_loss"] for r in h], label=f"{exp_id} (val)")
        axes[0].plot(ep, [r["train_loss"] for r in h], "--", alpha=0.6, label=f"{exp_id} (train)")
        axes[1].plot(ep, [r["val_macro_f1"] for r in h], label=exp_id)
    axes[0].set_title("Loss theo epoch")
    axes[1].set_title("Macro F1 trên val theo epoch")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    name = "08_cnn_learning_curves" + ("_smoke" if smoke else "") + ".png"
    fig.savefig(FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GĐ 8: CNN đối chứng (EfficientNet-B0) Baseline/Tuned × ảnh gốc/SAM.")
    p.add_argument("--arch", default="efficientnet_b0", choices=list(ARCH_SHORT))
    p.add_argument("--only", nargs="*", default=None, help="VD: effnet_tuned_sam")
    p.add_argument("--all-combos", action="store_true")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--epochs-scale", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--force", action="store_true")
    return p


def main() -> int:
    configure_utf8_stdio()
    a = build_parser().parse_args()
    run_stage8(a.arch, a.only, a.all_combos, a.device, a.num_workers, a.batch_size, a.epochs_scale, a.limit, a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
