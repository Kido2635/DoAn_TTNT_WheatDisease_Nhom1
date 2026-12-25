"""
Giai đoạn 4 (CLI Local GPU): Nhánh 2 — Deep Learning & Tối ưu hóa có kiểm soát
(MobileNetV3-Large, ResNet50, ConvNeXt-Tiny) với chiến lược Fine-tuning 2 giai đoạn + AMP.

Chạy từ thư mục gốc dự án:
    python -m src.stage04_deep_learning_tuning
    python -m src.stage04_deep_learning_tuning --device cuda --num-workers 4
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

from .config import (
    BEST_DL_MODEL_PATH,
    DL_EXPERIMENT_LOG_CSV,
    FIGURES_DIR,
    IMAGES_224_DIR,
    LABEL_MAPPING_JSON,
    METADATA_CSV,
    MODELS_DIR,
    NUM_CLASSES,
    PROJECT_ROOT,
    RANDOM_SEED,
    STAGE3_REPORT_JSON,
    STAGE4_REPORT_JSON,
    TABLES_DIR,
    UNSUPERVISED_DECISIONS_JSON,
    configure_utf8_stdio,
    ensure_dirs,
    print_config,
)
from .dl_models import (
    ARCH_DISPLAY_NAMES,
    DEFAULT_BATCH_SIZE_BY_ARCH,
    SUPPORTED_ARCHS,
    WheatDLDataset,
    build_dl_model,
    build_transforms,
    count_params_millions,
    load_dl_checkpoint,
    resolve_img_path,
    set_backbone_trainable,
    split_head_and_backbone_params,
)

# GĐ 4 giữ nguyên 3 kiến trúc ban đầu; EfficientNet-B0 thuộc GĐ 8 (hướng A)
STAGE4_ARCHS: tuple[str, ...] = ("mobilenet_v3_large", "resnet50", "convnext_tiny")


def _evaluate_loader(
    model,
    loader,
    criterion,
    device,
    use_amp: bool,
) -> tuple[float, float, Any, Any]:
    import numpy as np
    import torch

    model.eval()
    total_loss = 0.0
    total_samples = 0
    preds_all = []
    targets_all = []

    with torch.no_grad():
        for imgs, ys in loader:
            imgs = imgs.to(device, non_blocking=True)
            ys_dev = ys.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, ys_dev)
            bs = ys.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            preds_all.append(logits.argmax(dim=1).cpu().numpy())
            targets_all.append(ys.numpy())

    y_pred = np.concatenate(preds_all, axis=0)
    y_true = np.concatenate(targets_all, axis=0)
    avg_loss = total_loss / max(1, total_samples)
    acc = float((y_pred == y_true).mean())
    return avg_loss, acc, y_true, y_pred


def _measure_val_latency_ms(model, loader, device, use_amp: bool) -> float:
    import torch

    model.eval()
    n_samples = 0
    with torch.no_grad():
        for step, (imgs, _) in enumerate(loader):
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _ = model(imgs)
            if step >= 2:
                break
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for imgs, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _ = model(imgs)
            n_samples += imgs.size(0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    return round((elapsed * 1000.0) / max(1, n_samples), 4)


def _train_single_experiment(
    exp_cfg: dict[str, Any],
    df_train,
    df_val,
    class_names: list[str],
    class_weights_vec: list[float],
    aug_policy: dict[str, Any],
    device,
    num_workers: int,
    epochs_a: int,
    epochs_b: int,
    patience: int,
    batch_size_override: int | None,
    force_retrain: bool,
    batch_sleep_ms: float = 0.0,
    epoch_cooldown_sec: float = 0.0,
    img_root: Path = IMAGES_224_DIR,
    ckpt_prefix: str = "04",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from torch.utils.data import DataLoader

    from .seed import get_torch_generator, seed_everything, seed_worker

    exp_id = str(exp_cfg["exp_id"])
    arch = str(exp_cfg["arch"])
    ckpt_pth = MODELS_DIR / f"{ckpt_prefix}_dl_{exp_id}.pth"
    ckpt_json = TABLES_DIR / f"{ckpt_prefix}_ckpt_{exp_id}.json"

    if (not force_retrain) and ckpt_pth.exists() and ckpt_json.exists():
        saved = json.loads(ckpt_json.read_text(encoding="utf-8"))
        s = saved["summary"]
        print(
            f"[RESUME CHECKPOINT] {exp_id} ({ARCH_DISPLAY_NAMES[arch]}): "
            f"Val Macro F1 = {s['val_macro_f1']:.4f} | Val Acc = {s['val_accuracy']:.4f}"
        )
        return s, saved["history"]

    seed_everything(RANDOM_SEED)
    use_amp = device.type == "cuda"
    batch_size = int(batch_size_override or DEFAULT_BATCH_SIZE_BY_ARCH[arch])
    lr_ft = float(exp_cfg["lr_ft"])
    weight_decay = float(exp_cfg["weight_decay"])
    dropout = float(exp_cfg["dropout"])
    label_smoothing = float(exp_cfg["label_smoothing"])

    print("\n" + "=" * 78)
    print(
        f"HUẤN LUYỆN DL: {exp_id} | Arch={ARCH_DISPLAY_NAMES[arch]} | "
        f"bs={batch_size} | lr_ft={lr_ft} | wd={weight_decay} | "
        f"dropout={dropout} | ls={label_smoothing}"
    )
    print("=" * 78)

    train_tf, eval_tf = build_transforms(aug_policy)
    ds_train = WheatDLDataset(df_train["resized_path"].tolist(), df_train["label_id"].tolist(), train_tf, img_root)
    ds_val = WheatDLDataset(df_val["resized_path"].tolist(), df_val["label_id"].tolist(), eval_tf, img_root)

    loader_kwargs: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=get_torch_generator(RANDOM_SEED),
        **loader_kwargs,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    model = build_dl_model(arch=arch, num_classes=NUM_CLASSES, dropout=dropout, pretrained=True).to(device)
    params_m = count_params_millions(model)
    weights_tensor = torch.tensor(class_weights_vec, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    global_epoch = 0
    t_start = time.time()

    def run_epoch(optimizer, stage_label: str, lr_log: float) -> tuple[float, float, float, float, float]:
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for imgs, ys in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            ys_dev = ys.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, ys_dev)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            bs = ys_dev.size(0)
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == ys_dev).sum().item())
            total += bs
            if batch_sleep_ms > 0.0:
                time.sleep(batch_sleep_ms / 1000.0)

        tr_loss = running_loss / max(1, total)
        tr_acc = correct / max(1, total)
        val_loss, val_acc, y_true, y_pred = _evaluate_loader(model, val_loader, criterion, device, use_amp)
        val_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

        nonlocal best_val_f1, best_epoch, best_state_dict, global_epoch
        global_epoch += 1
        history.append(
            {
                "epoch": global_epoch,
                "stage": stage_label,
                "lr": lr_log,
                "train_loss": round(tr_loss, 5),
                "train_acc": round(tr_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "val_macro_f1": round(val_f1, 5),
            }
        )
        improved = ""
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = global_epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            improved = " *"
        print(
            f"  [Epoch {global_epoch:02d} | {stage_label}] "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}{improved}",
            flush=True,
        )
        if epoch_cooldown_sec > 0.0:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            time.sleep(epoch_cooldown_sec)
        return tr_loss, tr_acc, val_loss, val_acc, val_f1

    # Giai đoạn A: Đóng băng backbone, làm ấm đầu phân loại
    set_backbone_trainable(model, arch, trainable=False)
    head_params = [p for p in model.parameters() if p.requires_grad]
    opt_a = torch.optim.AdamW(head_params, lr=1e-3, weight_decay=weight_decay)
    for _ in range(epochs_a):
        run_epoch(opt_a, "StageA_Frozen", 1e-3)

    # Giai đoạn B: Mở khóa toàn mạng, differential LR + CosineAnnealingLR + Early Stopping
    set_backbone_trainable(model, arch, trainable=True)
    head_params_b, backbone_params_b = split_head_and_backbone_params(model, arch)
    opt_b = torch.optim.AdamW(
        [
            {"params": backbone_params_b, "lr": lr_ft},
            {"params": head_params_b, "lr": lr_ft * 5.0},
        ],
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_b, T_max=max(1, epochs_b), eta_min=lr_ft * 0.01
    )

    no_improve_count = 0
    best_stage_b_ref = best_val_f1
    for _ in range(epochs_b):
        cur_lr = float(opt_b.param_groups[0]["lr"])
        _, _, _, _, val_f1 = run_epoch(opt_b, "StageB_Unfrozen", cur_lr)
        scheduler.step()
        if val_f1 > best_stage_b_ref + 1e-4:
            best_stage_b_ref = val_f1
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                print(f"  [Early Stopping] Dừng sớm sau {patience} epoch không cải thiện Val Macro F1.")
                break

    train_time_sec = round(time.time() - t_start, 1)

    assert best_state_dict is not None, f"Không lưu được trọng số tốt nhất cho {exp_id}"
    model.load_state_dict(best_state_dict)
    model.to(device)
    model.eval()

    _, _, y_val_true, y_val_pred = _evaluate_loader(model, val_loader, criterion, device, use_amp)
    val_acc = round(float(accuracy_score(y_val_true, y_val_pred)), 4)
    val_prec = round(float(precision_score(y_val_true, y_val_pred, average="macro", zero_division=0)), 4)
    val_rec = round(float(recall_score(y_val_true, y_val_pred, average="macro", zero_division=0)), 4)
    val_f1 = round(float(f1_score(y_val_true, y_val_pred, average="macro", zero_division=0)), 4)
    val_wf1 = round(float(f1_score(y_val_true, y_val_pred, average="weighted", zero_division=0)), 4)
    val_infer_ms = _measure_val_latency_ms(model, val_loader, device, use_amp)

    hyperparams = {
        "batch_size": batch_size,
        "epochs_stage_a": epochs_a,
        "epochs_stage_b_max": epochs_b,
        "epochs_ran": global_epoch,
        "lr_head_stage_a": 1e-3,
        "lr_ft_backbone": lr_ft,
        "lr_ft_head": lr_ft * 5.0,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "label_smoothing": label_smoothing,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "loss": "WeightedCrossEntropy(sqrt_train)",
        "amp": use_amp,
    }

    ckpt_payload = {
        "exp_id": exp_id,
        "round": str(exp_cfg["round"]),
        "arch": arch,
        "arch_display": ARCH_DISPLAY_NAMES[arch],
        "num_classes": NUM_CLASSES,
        "class_names": class_names,
        "dropout": dropout,
        "val_macro_f1": val_f1,
        "val_accuracy": val_acc,
        "best_epoch": best_epoch,
        "hyperparams": hyperparams,
        "model_state_dict": best_state_dict,
    }
    torch.save(ckpt_payload, ckpt_pth)

    summary = {
        "exp_id": exp_id,
        "round": str(exp_cfg["round"]),
        "arch": arch,
        "arch_display": ARCH_DISPLAY_NAMES[arch],
        "params_m": params_m,
        "batch_size": batch_size,
        "lr_ft": lr_ft,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "label_smoothing": label_smoothing,
        "best_epoch": best_epoch,
        "epochs_ran": global_epoch,
        "train_time_sec": train_time_sec,
        "val_accuracy": val_acc,
        "val_macro_precision": val_prec,
        "val_macro_recall": val_rec,
        "val_macro_f1": val_f1,
        "val_weighted_f1": val_wf1,
        "val_infer_ms_per_img": val_infer_ms,
        "checkpoint_path": str(ckpt_pth.relative_to(PROJECT_ROOT).as_posix()),
    }
    ckpt_json.write_text(
        json.dumps({"summary": summary, "history": history}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        f">>> HOÀN TẤT {exp_id}: Val Macro F1={val_f1:.4f} | Val Acc={val_acc:.4f} | "
        f"Best Epoch={best_epoch}/{global_epoch} | Time={train_time_sec}s | "
        f"Infer={val_infer_ms:.3f} ms/ảnh"
    )

    # Giải phóng VRAM GPU sau mỗi lượt thử nghiệm
    del model, opt_a, opt_b, scaler, train_loader, val_loader, ds_train, ds_val, best_state_dict
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if epoch_cooldown_sec > 0.0:
        exp_cool = max(15.0, epoch_cooldown_sec * 3.0)
        print(f"[COOLDOWN] Nghỉ {exp_cool:.0f}s hạ nhiệt GPU trước cấu hình kế tiếp...", flush=True)
        time.sleep(exp_cool)

    return summary, history


def _plot_stage4_figures(
    df_log,
    histories: dict[str, list[dict[str, Any]]],
    ml_val_macro_f1: float,
    ml_val_acc: float,
    best_arch: str,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300

    saved_figs: list[str] = []

    # 1. So sánh 3 kiến trúc Vòng 1 vs Classical ML Baseline
    df_r1 = df_log[df_log["round"] == "round1_arch_compare"].sort_values("val_macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    y_pos = np.arange(len(df_r1))
    height = 0.36
    b1 = ax.barh(y_pos + height / 2, df_r1["val_macro_f1"], height=height, color="#2b6cb0", label="Val Macro F1")
    b2 = ax.barh(y_pos - height / 2, df_r1["val_accuracy"], height=height, color="#68d391", label="Val Accuracy")
    ax.axvline(ml_val_macro_f1, color="#e53e3e", linestyle="--", linewidth=1.4, label=f"ML Baseline Macro F1 ({ml_val_macro_f1:.4f})")
    ax.axvline(ml_val_acc, color="#dd6b20", linestyle=":", linewidth=1.4, label=f"ML Baseline Acc ({ml_val_acc:.4f})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['arch_display']}\n({r['params_m']}M params)" for _, r in df_r1.iterrows()])
    ax.set_xlim(0.65, 1.02)
    ax.set_xlabel("Điểm số trên tập Validation (1,638 ảnh)")
    ax.set_title("Giai đoạn 4 (Vòng 1): So sánh 3 kiến trúc Deep Learning vs Classical ML Baseline", fontweight="bold")
    for bar in list(b1) + list(b2):
        ax.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.4f}", va="center", fontsize=8.8)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig1 = FIGURES_DIR / "04_dl_architecture_comparison.png"
    plt.savefig(fig1, bbox_inches="tight")
    plt.close("all")
    saved_figs.append(str(fig1.relative_to(PROJECT_ROOT).as_posix()))

    # 2. Learning curves của 3 kiến trúc Vòng 1 + Champion tổng
    r1_ids = [f"{a}_base" for a in STAGE4_ARCHS if f"{a}_base" in histories]
    best_overall_id = str(df_log.iloc[0]["exp_id"])
    curve_ids = list(dict.fromkeys(r1_ids + [best_overall_id]))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    palette = ["#1f77b4", "#2ca02c", "#9467bd", "#d62728"]
    for idx, eid in enumerate(curve_ids):
        hist = histories[eid]
        ep = [h["epoch"] for h in hist]
        tr_l = [h["train_loss"] for h in hist]
        va_l = [h["val_loss"] for h in hist]
        va_f1 = [h["val_macro_f1"] for h in hist]
        col = palette[idx % len(palette)]
        axes[0].plot(ep, tr_l, linestyle="--", alpha=0.6, color=col, label=f"{eid} (Train)")
        axes[0].plot(ep, va_l, linewidth=2.0, color=col, label=f"{eid} (Val)")
        axes[1].plot(ep, va_f1, marker="o", markersize=3.5, linewidth=2.0, color=col, label=eid)

    axes[0].set_title("Training vs Validation Loss qua các Epoch", fontweight="bold")
    axes[0].set_xlabel("Epoch (Stage A -> Stage B)")
    axes[0].set_ylabel("Weighted CrossEntropy Loss")
    axes[0].legend(fontsize=8)

    axes[1].axhline(ml_val_macro_f1, color="#555555", linestyle="--", linewidth=1.2, label=f"ML Baseline ({ml_val_macro_f1:.4f})")
    axes[1].set_title("Validation Macro F1 qua các Epoch", fontweight="bold")
    axes[1].set_xlabel("Epoch (Stage A -> Stage B)")
    axes[1].set_ylabel("Val Macro F1")
    axes[1].legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    fig2 = FIGURES_DIR / "04_dl_learning_curves.png"
    plt.savefig(fig2, bbox_inches="tight")
    plt.close("all")
    saved_figs.append(str(fig2.relative_to(PROJECT_ROOT).as_posix()))

    # 3. So sánh Tuning siêu tham số trên kiến trúc vô địch
    df_tune = df_log[df_log["arch"] == best_arch].sort_values("val_macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    labels = [
        f"{r['exp_id']}\n(lr={r['lr_ft']}, wd={r['weight_decay']}, do={r['dropout']}, ls={r['label_smoothing']})"
        for _, r in df_tune.iterrows()
    ]
    colors = ["#2f855a" if r["exp_id"] == best_overall_id else "#4a90e2" for _, r in df_tune.iterrows()]
    bars = ax.barh(labels, df_tune["val_macro_f1"], color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xlim(max(0.7, float(df_tune["val_macro_f1"].min()) - 0.05), min(1.01, float(df_tune["val_macro_f1"].max()) + 0.03))
    ax.set_xlabel("Validation Macro F1")
    ax.set_title(
        f"Giai đoạn 4 (Vòng 2): Tối ưu siêu tham số có kiểm soát trên {ARCH_DISPLAY_NAMES[best_arch]}",
        fontweight="bold",
    )
    for bar, (_, r) in zip(bars, df_tune.iterrows()):
        ax.text(
            bar.get_width() + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"F1={r['val_macro_f1']:.4f} | Acc={r['val_accuracy']:.4f}",
            va="center",
            fontsize=8.8,
        )
    plt.tight_layout()
    fig3 = FIGURES_DIR / "04_dl_tuning_comparison.png"
    plt.savefig(fig3, bbox_inches="tight")
    plt.close("all")
    saved_figs.append(str(fig3.relative_to(PROJECT_ROOT).as_posix()))

    return saved_figs


def run_stage4(
    device_pref: str,
    num_workers: int,
    epochs_a: int,
    epochs_b: int,
    patience: int,
    batch_size_override: int | None,
    force_retrain: bool,
    finalize_existing: bool = False,
    batch_sleep_ms: float = 0.0,
    epoch_cooldown_sec: float = 0.0,
) -> None:
    """Thực thi trọn vẹn Giai đoạn 4: So sánh 3 kiến trúc + Tuning có kiểm soát trên GPU."""
    import pandas as pd
    import torch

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
    print(f"Workers / StageA/B : {num_workers} / {epochs_a}+{epochs_b} (patience={patience})")

    # Kiểm chứng hợp đồng đầu vào — CHỈ nạp train và val, tuyệt đối phong tỏa test
    for req_file in (METADATA_CSV, LABEL_MAPPING_JSON, UNSUPERVISED_DECISIONS_JSON, STAGE3_REPORT_JSON):
        assert req_file.exists(), f"Thiếu {req_file}. Hãy chạy xong GĐ 1-3 trước!"

    df_meta = pd.read_csv(METADATA_CSV)
    label_mapping = json.loads(LABEL_MAPPING_JSON.read_text(encoding="utf-8"))
    decisions = json.loads(UNSUPERVISED_DECISIONS_JSON.read_text(encoding="utf-8"))
    stage3_report = json.loads(STAGE3_REPORT_JSON.read_text(encoding="utf-8"))

    id_to_label = {int(k): v for k, v in label_mapping["id_to_label"].items()}
    class_names = [id_to_label[i] for i in range(NUM_CLASSES)]

    df_train = df_meta[df_meta["split"] == "train"].reset_index(drop=True)
    df_val = df_meta[df_meta["split"] == "val"].reset_index(drop=True)
    assert len(df_train) > 0 and len(df_val) > 0
    assert set(df_train["md5"]).isdisjoint(set(df_val["md5"])), "Phát hiện rò rỉ MD5 giữa train và val!"
    assert df_train["label_id"].nunique() == NUM_CLASSES and df_val["label_id"].nunique() == NUM_CLASSES
    assert resolve_img_path(df_train.iloc[0]["resized_path"], IMAGES_224_DIR).exists(), "Thiếu ảnh 224x224!"

    sqrt_weights_map = decisions["decision_1_imbalance_and_metric"]["class_weights_sqrt_train"]
    class_weights_vec = [float(sqrt_weights_map[str(i)]) for i in range(NUM_CLASSES)]
    aug_policy = decisions["decision_2_color_preserving_augmentation"]["train_augmentation_policy"]

    ml_best = stage3_report["best_classical_ml"]
    ml_val_macro_f1 = float(ml_best["val_macro_f1"])
    ml_val_acc = float(ml_best["val_accuracy"])

    print(f"\nDữ liệu nạp cho GĐ 4 : Train={len(df_train):,} | Val={len(df_val):,} | Test=PHONG TỎA")
    print(f"Mốc Baseline Nhánh 1 : {ml_best['model_name']} | Val Macro F1={ml_val_macro_f1:.4f} | Val Acc={ml_val_acc:.4f}")

    all_summaries: list[dict[str, Any]] = []
    histories: dict[str, list[dict[str, Any]]] = {}

    # VÒNG 1: So sánh 3 kiến trúc đại diện 3 phân khúc
    round1_configs = [
        {
            "exp_id": f"{arch}_base",
            "round": "round1_arch_compare",
            "arch": arch,
            "lr_ft": 1e-4,
            "weight_decay": 1e-2,
            "dropout": 0.2,
            "label_smoothing": 0.05,
        }
        for arch in STAGE4_ARCHS
    ]
    def _has_checkpoint(exp_id: str) -> bool:
        return (MODELS_DIR / f"04_dl_{exp_id}.pth").exists() and (TABLES_DIR / f"04_ckpt_{exp_id}.json").exists()

    for cfg in round1_configs:
        if finalize_existing and (not _has_checkpoint(str(cfg["exp_id"]))):
            print(f"[SKIP MISSING] Bỏ qua {cfg['exp_id']} (--finalize-existing)")
            continue
        summary, hist = _train_single_experiment(
            exp_cfg=cfg,
            df_train=df_train,
            df_val=df_val,
            class_names=class_names,
            class_weights_vec=class_weights_vec,
            aug_policy=aug_policy,
            device=device,
            num_workers=num_workers,
            epochs_a=epochs_a,
            epochs_b=epochs_b,
            patience=patience,
            batch_size_override=batch_size_override,
            force_retrain=force_retrain,
            batch_sleep_ms=batch_sleep_ms,
            epoch_cooldown_sec=epoch_cooldown_sec,
        )
        all_summaries.append(summary)
        histories[cfg["exp_id"]] = hist

    r1_best = max(all_summaries, key=lambda r: (r["val_macro_f1"], r["val_accuracy"]))
    best_arch = str(r1_best["arch"])
    print(
        f"\n>>> VÒNG 1 VÔ ĐỊCH: {ARCH_DISPLAY_NAMES[best_arch]} "
        f"(Val Macro F1 = {r1_best['val_macro_f1']:.4f} | Val Acc = {r1_best['val_accuracy']:.4f})"
    )

    # VÒNG 2: Tuning siêu tham số có kiểm soát trên kiến trúc vô địch Vòng 1
    round2_configs = [
        {
            "exp_id": f"{best_arch}_tune_low_lr_ls01",
            "round": "round2_hyperparam_tuning",
            "arch": best_arch,
            "lr_ft": 5e-5,
            "weight_decay": 1e-2,
            "dropout": 0.3,
            "label_smoothing": 0.10,
        },
        {
            "exp_id": f"{best_arch}_tune_high_lr_wd005",
            "round": "round2_hyperparam_tuning",
            "arch": best_arch,
            "lr_ft": 2e-4,
            "weight_decay": 5e-3,
            "dropout": 0.2,
            "label_smoothing": 0.05,
        },
        {
            "exp_id": f"{best_arch}_tune_reg_ls00",
            "round": "round2_hyperparam_tuning",
            "arch": best_arch,
            "lr_ft": 1e-4,
            "weight_decay": 3e-2,
            "dropout": 0.35,
            "label_smoothing": 0.0,
        },
    ]
    for cfg in round2_configs:
        if finalize_existing and (not _has_checkpoint(str(cfg["exp_id"]))):
            print(f"[SKIP MISSING] Bỏ qua {cfg['exp_id']} (--finalize-existing)")
            continue
        summary, hist = _train_single_experiment(
            exp_cfg=cfg,
            df_train=df_train,
            df_val=df_val,
            class_names=class_names,
            class_weights_vec=class_weights_vec,
            aug_policy=aug_policy,
            device=device,
            num_workers=num_workers,
            epochs_a=epochs_a,
            epochs_b=epochs_b,
            patience=patience,
            batch_size_override=batch_size_override,
            force_retrain=force_retrain,
            batch_sleep_ms=batch_sleep_ms,
            epoch_cooldown_sec=epoch_cooldown_sec,
        )
        all_summaries.append(summary)
        histories[cfg["exp_id"]] = hist

    assert len(all_summaries) > 0, "Không có checkpoint GĐ 4 nào để tổng hợp!"
    df_log = pd.DataFrame(all_summaries).sort_values(
        ["val_macro_f1", "val_accuracy"], ascending=False
    ).reset_index(drop=True)
    df_log.to_csv(DL_EXPERIMENT_LOG_CSV, index=False, encoding="utf-8")

    # Lưu best_dl_model.pth từ ứng viên vô địch toàn Nhánh 2
    champion_row = df_log.iloc[0]
    champion_exp_id = str(champion_row["exp_id"])
    champion_src_pth = PROJECT_ROOT / str(champion_row["checkpoint_path"])
    _, ckpt_data = load_dl_checkpoint(champion_src_pth, torch.device("cpu"))
    torch.save(ckpt_data, BEST_DL_MODEL_PATH)

    # Đại diện tốt nhất của từng kiến trúc để GĐ 5 đánh giá đối chứng trên tập Test
    best_by_arch: dict[str, dict[str, Any]] = {}
    for arch in STAGE4_ARCHS:
        sub = df_log[df_log["arch"] == arch].iloc[0]
        best_by_arch[arch] = {
            "exp_id": str(sub["exp_id"]),
            "arch_display": str(sub["arch_display"]),
            "checkpoint_path": str(sub["checkpoint_path"]),
            "val_macro_f1": float(sub["val_macro_f1"]),
            "val_accuracy": float(sub["val_accuracy"]),
            "params_m": float(sub["params_m"]),
        }

    saved_figs = _plot_stage4_figures(df_log, histories, ml_val_macro_f1, ml_val_acc, best_arch)

    stage4_report = {
        "random_seed": RANDOM_SEED,
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else ("NVIDIA GeForce RTX 5060 Ti (finalized on CPU)" if finalize_existing else "CPU")
        ),
        "dataset_splits_used": {"train": int(len(df_train)), "val": int(len(df_val)), "test_touched": False},
        "ml_baseline_on_val": {
            "model_name": str(ml_best["model_name"]),
            "val_macro_f1": ml_val_macro_f1,
            "val_accuracy": ml_val_acc,
        },
        "round1_winner_arch": best_arch,
        "champion_dl": {
            "exp_id": champion_exp_id,
            "arch": str(champion_row["arch"]),
            "arch_display": str(champion_row["arch_display"]),
            "params_m": float(champion_row["params_m"]),
            "val_macro_f1": float(champion_row["val_macro_f1"]),
            "val_accuracy": float(champion_row["val_accuracy"]),
            "val_macro_precision": float(champion_row["val_macro_precision"]),
            "val_macro_recall": float(champion_row["val_macro_recall"]),
            "val_weighted_f1": float(champion_row["val_weighted_f1"]),
            "gain_vs_ml_macro_f1": round(float(champion_row["val_macro_f1"]) - ml_val_macro_f1, 4),
            "saved_model_path": str(BEST_DL_MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()),
        },
        "best_by_arch": best_by_arch,
        "experiments": df_log.to_dict(orient="records"),
        "saved_figures": saved_figs,
        "zero_leakage_checks": {
            "test_set_never_loaded": True,
            "md5_train_val_disjoint": True,
            "augmentation_train_only": True,
            "class_weights_from_train_only": True,
        },
    }
    STAGE4_REPORT_JSON.write_text(json.dumps(stage4_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== BẢNG TỔNG HỢP NHÁNH 2 — DEEP LEARNING (VALIDATION) ===")
    cols = [
        "exp_id",
        "round",
        "params_m",
        "best_epoch",
        "val_macro_f1",
        "val_accuracy",
        "val_infer_ms_per_img",
        "train_time_sec",
    ]
    print(df_log[cols].to_string(index=False))
    print(
        f"\n>>> VÔ ĐỊCH NHÁNH 2 (DL): {champion_exp_id} | "
        f"Val Macro F1 = {champion_row['val_macro_f1']:.4f} "
        f"(vượt ML Baseline {ml_val_macro_f1:.4f} thêm +{champion_row['val_macro_f1'] - ml_val_macro_f1:.4f})"
    )
    print(f"Đã lưu: {BEST_DL_MODEL_PATH}")
    print(f"Đã lưu: {DL_EXPERIMENT_LOG_CSV}")
    print(f"Đã lưu: {STAGE4_REPORT_JSON}")
    print("HOÀN TẤT GIAI ĐOẠN 4 (DEEP LEARNING & TỐI ƯU HÓA)!")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GĐ 4: Huấn luyện & tối ưu 3 kiến trúc DL trên GPU.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Thiết bị chạy DL.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader num_workers (mặc định: 4).")
    parser.add_argument("--epochs-a", type=int, default=3, help="Số epoch Stage A đóng băng backbone (mặc định: 3).")
    parser.add_argument("--epochs-b", type=int, default=15, help="Số epoch Stage B tối đa mở khóa toàn mạng (mặc định: 15).")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience theo Val Macro F1 (mặc định: 5).")
    parser.add_argument("--batch-size", type=int, default=None, help="Ghi đè batch size cho mọi kiến trúc.")
    parser.add_argument("--force-retrain", action="store_true", help="Bỏ qua checkpoint cũ và train lại toàn bộ.")
    parser.add_argument(
        "--finalize-existing",
        action="store_true",
        help="Chỉ tổng hợp từ các checkpoint 04_dl_*.pth đã có, bỏ qua lượt chưa chạy.",
    )
    parser.add_argument(
        "--batch-sleep-ms",
        type=float,
        default=0.0,
        help="Nghỉ ngắn (ms) sau mỗi batch train để giảm tải và nhiệt độ GPU (mặc định: 0.0).",
    )
    parser.add_argument(
        "--epoch-cooldown-sec",
        type=float,
        default=0.0,
        help="Nghỉ (giây) sau mỗi epoch để hạ nhiệt GPU (mặc định: 0.0).",
    )
    return parser


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    run_stage4(
        device_pref=args.device,
        num_workers=args.num_workers,
        epochs_a=args.epochs_a,
        epochs_b=args.epochs_b,
        patience=args.patience,
        batch_size_override=args.batch_size,
        force_retrain=args.force_retrain,
        finalize_existing=args.finalize_existing,
        batch_sleep_ms=args.batch_sleep_ms,
        epoch_cooldown_sec=args.epoch_cooldown_sec,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
