"""
Giai đoạn 5 (CLI Local GPU): Mở khóa tập Test (15%, 1.638 ảnh) đúng 1 lần duy nhất,
so sánh công bằng Classical ML vs Deep Learning, khép vòng cặp bệnh khó từ GĐ 2 và chạy Grad-CAM XAI.

Chạy từ thư mục gốc dự án:
    python -m src.stage05_test_evaluation_xai
    python -m src.stage05_test_evaluation_xai --device cuda --num-workers 4
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

from .config import (
    BEST_CLASSICAL_ML_PATH,
    BEST_DL_MODEL_PATH,
    FEATURES_PCA_NPZ,
    FIGURES_DIR,
    FINAL_TEST_COMPARISON_CSV,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGES_224_DIR,
    LABEL_MAPPING_JSON,
    METADATA_CSV,
    NUM_CLASSES,
    PER_CLASS_METRICS_CSV,
    PROJECT_ROOT,
    RANDOM_SEED,
    STAGE4_REPORT_JSON,
    STAGE5_REPORT_JSON,
    TABLES_DIR,
    UNSUPERVISED_DECISIONS_JSON,
    configure_utf8_stdio,
    ensure_dirs,
    print_config,
)
from .dl_models import (
    WheatDLDataset,
    build_transforms,
    count_params_millions,
    get_gradcam_target_layer,
    load_dl_checkpoint,
    resolve_img_path,
)


def _compute_metrics(y_true, y_pred, healthy_id: int) -> dict[str, Any]:
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    diseased_mask = y_true != healthy_id
    fn_healthy_cnt = int(np.sum(diseased_mask & (y_pred == healthy_id)))
    fn_healthy_rate = round(100.0 * fn_healthy_cnt / max(1, int(diseased_mask.sum())), 2)
    return {
        "test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "test_macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "test_macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "test_macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "test_weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "fn_to_healthy_count": fn_healthy_cnt,
        "fn_to_healthy_rate_pct": fn_healthy_rate,
    }


def _evaluate_dl_on_test(model, loader, device) -> tuple[Any, Any, float]:
    import numpy as np
    import torch

    use_amp = device.type == "cuda"
    model.eval()

    # Warmup 5 batch trước khi đo thời gian suy luận
    with torch.no_grad():
        for step, (imgs, _) in enumerate(loader):
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _ = model(imgs)
            if step >= 4:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    probs_all = []
    preds_all = []
    n_samples = 0
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
            probs = torch.softmax(logits.float(), dim=1)
            probs_all.append(probs.cpu().numpy())
            preds_all.append(probs.argmax(dim=1).cpu().numpy())
            n_samples += imgs.size(0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    infer_ms = round((elapsed * 1000.0) / max(1, n_samples), 4)
    return np.concatenate(preds_all, axis=0), np.concatenate(probs_all, axis=0), infer_ms


def _measure_single_image_latency_ms(model, ds_test, device, n_warmup: int = 20, n_iters: int = 100) -> float:
    import torch

    use_amp = device.type == "cuda"
    model.eval()
    sample_x, _ = ds_test[0]
    sample_x = sample_x.unsqueeze(0).to(device)
    with torch.no_grad():
        for _ in range(n_warmup):
            with torch.amp.autocast("cuda", enabled=use_amp):
                _ = model(sample_x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_run = min(n_iters, len(ds_test))
        for i in range(n_run):
            x_i, _ = ds_test[i]
            x_i = x_i.unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _ = model(x_i)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    return round((elapsed * 1000.0) / max(1, n_run), 4)


def _compute_gradcam(model, arch: str, img_tensor, target_class: int, device) -> Any:
    """Tính heatmap Grad-CAM 224x224 thuần PyTorch bằng forward + full backward hook."""
    import torch
    import torch.nn.functional as F

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    target_layer = get_gradcam_target_layer(model, arch)

    def fwd_hook(_mod, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_mod, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        x = img_tensor.unsqueeze(0).to(device).requires_grad_(True)
        logits = model(x)
        score = logits[0, int(target_class)]
        score.backward()

        acts = activations[0]
        grads = gradients[0]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam_up = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam_np = cam_up.cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = cam_np * 0.0
        return cam_np
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)


def _select_gradcam_cases(
    y_true,
    y_pred,
    y_probs,
    class_names: list[str],
    top_pairs: list[dict[str, Any]],
    healthy_id: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import numpy as np

    confs = y_probs.max(axis=1)

    # 1. Chọn 4 ca đoán đúng thuộc các lớp khác nhau (độ tin cậy cao)
    correct_indices = np.where(y_true == y_pred)[0]
    correct_sorted = correct_indices[np.argsort(-confs[correct_indices])]
    chosen_correct: list[dict[str, Any]] = []
    seen_classes: set[int] = set()
    for idx in correct_sorted:
        cid = int(y_true[idx])
        if cid in seen_classes:
            continue
        seen_classes.add(cid)
        chosen_correct.append(
            {
                "index": int(idx),
                "true_id": cid,
                "pred_id": int(y_pred[idx]),
                "true_name": class_names[cid],
                "pred_name": class_names[int(y_pred[idx])],
                "confidence": round(float(confs[idx]), 4),
                "category": "correct",
            }
        )
        if len(chosen_correct) == 4:
            break

    # 2. Chọn 4 ca đoán sai tiêu biểu (ưu tiên FN->Healthy hoặc cặp bệnh khó GĐ 2)
    wrong_indices = np.where(y_true != y_pred)[0]
    wrong_sorted = wrong_indices[np.argsort(-confs[wrong_indices])]
    hard_pair_sets = [{p["class_a"], p["class_b"]} for p in top_pairs]

    chosen_errors: list[dict[str, Any]] = []
    used_err_idx: set[int] = set()

    def _add_err(idx_val: int, tag: str) -> None:
        used_err_idx.add(idx_val)
        tid = int(y_true[idx_val])
        pid = int(y_pred[idx_val])
        chosen_errors.append(
            {
                "index": int(idx_val),
                "true_id": tid,
                "pred_id": pid,
                "true_name": class_names[tid],
                "pred_name": class_names[pid],
                "confidence": round(float(confs[idx_val]), 4),
                "category": tag,
            }
        )

    # Ưu tiên 1 ca FN -> Healthy nếu có
    for idx in wrong_sorted:
        if int(y_pred[idx]) == healthy_id and int(y_true[idx]) != healthy_id:
            _add_err(int(idx), "fn_to_healthy")
            break

    # Ưu tiên các ca nằm trong cặp khó GĐ 2
    for idx in wrong_sorted:
        if len(chosen_errors) >= 4:
            break
        if int(idx) in used_err_idx:
            continue
        pair_set = {class_names[int(y_true[idx])], class_names[int(y_pred[idx])]}
        if pair_set in hard_pair_sets:
            _add_err(int(idx), "hard_pair_g2")

    # Điền thêm các ca sai độ tin cậy cao còn lại nếu chưa đủ 4
    for idx in wrong_sorted:
        if len(chosen_errors) >= 4:
            break
        if int(idx) in used_err_idx:
            continue
        _add_err(int(idx), "high_conf_error")

    return chosen_correct, chosen_errors


def _plot_stage5_figures(
    df_comp,
    cm_norm,
    class_names: list[str],
    champ_model,
    champ_arch: str,
    champ_name: str,
    ds_test,
    correct_cases: list[dict[str, Any]],
    error_cases: list[dict[str, Any]],
    device,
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

    # 1. Biểu đồ so sánh ML vs DL trên tập Test
    df_plot = df_comp.sort_values("test_macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 5.4))
    y_pos = np.arange(len(df_plot))
    h = 0.36
    b1 = ax.barh(y_pos + h / 2, df_plot["test_macro_f1"], height=h, color="#2b6cb0", label="Test Macro F1")
    b2 = ax.barh(y_pos - h / 2, df_plot["test_accuracy"], height=h, color="#48bb78", label="Test Accuracy")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['model_name']} [{r['branch']}]" for _, r in df_plot.iterrows()])
    ax.set_xlim(max(0.5, float(df_plot["test_macro_f1"].min()) - 0.1), 1.03)
    ax.set_xlabel("Điểm số trên tập Test độc lập (1,638 ảnh)")
    ax.set_title("Giai đoạn 5: So sánh công bằng Classical ML vs Deep Learning trên tập Test", fontweight="bold")
    for bar in list(b1) + list(b2):
        ax.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.4f}", va="center", fontsize=8.8)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig1 = FIGURES_DIR / "05_ml_vs_dl_test_comparison.png"
    plt.savefig(fig1, bbox_inches="tight")
    plt.close("all")
    saved_figs.append(str(fig1.relative_to(PROJECT_ROOT).as_posix()))

    # 2. Confusion Matrix chuẩn hóa theo hàng của mô hình vô địch
    fig, ax = plt.subplots(figsize=(13.5, 11.2))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Tỷ lệ (%) theo lớp thật"},
        ax=ax,
    )
    ax.set_xlabel("Nhãn dự đoán (Predicted)", fontweight="bold")
    ax.set_ylabel("Nhãn thật (Ground Truth)", fontweight="bold")
    ax.set_title(f"Confusion Matrix trên tập Test (%) — {champ_name}", fontweight="bold", pad=12)
    plt.xticks(rotation=40, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig2 = FIGURES_DIR / "05_test_confusion_matrix.png"
    plt.savefig(fig2, bbox_inches="tight")
    plt.close("all")
    saved_figs.append(str(fig2.relative_to(PROJECT_ROOT).as_posix()))

    # 3. Lưới Grad-CAM: 4 ca đúng (2 hàng trên) + 4 ca sai (2 hàng dưới)
    mean_arr = np.array(IMAGENET_MEAN, dtype=np.float32)
    std_arr = np.array(IMAGENET_STD, dtype=np.float32)
    cmap_jet = plt.get_cmap("jet")

    all_cases = [(c, "ĐOÁN ĐÚNG") for c in correct_cases] + [(c, "ĐOÁN SAI") for c in error_cases]
    fig, axes = plt.subplots(4, 4, figsize=(15.5, 15.0))
    for i, (case, status_lbl) in enumerate(all_cases):
        row_idx = i // 2
        col_pair = (i % 2) * 2
        x_tensor, _ = ds_test[case["index"]]
        cam = _compute_gradcam(champ_model, champ_arch, x_tensor, case["pred_id"], device)

        img_np = x_tensor.permute(1, 2, 0).numpy() * std_arr + mean_arr
        img_np = np.clip(img_np, 0.0, 1.0)
        heat_rgb = cmap_jet(cam)[..., :3]
        overlay = np.clip(0.58 * img_np + 0.42 * heat_rgb, 0.0, 1.0)

        ax_orig = axes[row_idx, col_pair]
        ax_cam = axes[row_idx, col_pair + 1]
        ax_orig.imshow(img_np)
        ax_cam.imshow(overlay)

        title_color = "#1e7e34" if status_lbl == "ĐOÁN ĐÚNG" else "#c82333"
        ax_orig.set_title(f"[{status_lbl}] Gốc: {case['true_name']}", fontsize=9.5, fontweight="bold", color=title_color)
        ax_cam.set_title(
            f"Grad-CAM | Pred: {case['pred_name']} ({case['confidence'] * 100:.1f}%)",
            fontsize=9.2,
            color=title_color,
        )
        ax_orig.axis("off")
        ax_cam.axis("off")

    for j in range(len(all_cases), 8):
        row_idx = j // 2
        col_pair = (j % 2) * 2
        axes[row_idx, col_pair].axis("off")
        axes[row_idx, col_pair + 1].axis("off")

    fig.suptitle(
        f"Grad-CAM Explainability trên tập Test ({champ_name}) — 4 ca Đúng (trên) & 4 ca Sai (dưới)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    fig3 = FIGURES_DIR / "05_gradcam_correct_and_errors.png"
    plt.savefig(fig3, bbox_inches="tight")
    plt.close("all")
    saved_figs.append(str(fig3.relative_to(PROJECT_ROOT).as_posix()))

    return saved_figs


def run_stage5(device_pref: str, num_workers: int, batch_size: int) -> None:
    """Thực thi trọn vẹn Giai đoạn 5: Đánh giá tập Test + Khép vòng GĐ 2 + Grad-CAM."""
    import joblib
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import classification_report, confusion_matrix
    from torch.utils.data import DataLoader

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

    for req_file in (
        METADATA_CSV,
        LABEL_MAPPING_JSON,
        FEATURES_PCA_NPZ,
        UNSUPERVISED_DECISIONS_JSON,
        BEST_CLASSICAL_ML_PATH,
        BEST_DL_MODEL_PATH,
        STAGE4_REPORT_JSON,
    ):
        assert req_file.exists(), f"Thiếu {req_file}. Hãy chạy xong GĐ 1-4 trước!"

    df_meta = pd.read_csv(METADATA_CSV)
    label_mapping = json.loads(LABEL_MAPPING_JSON.read_text(encoding="utf-8"))
    decisions = json.loads(UNSUPERVISED_DECISIONS_JSON.read_text(encoding="utf-8"))
    stage4_report = json.loads(STAGE4_REPORT_JSON.read_text(encoding="utf-8"))

    id_to_label = {int(k): v for k, v in label_mapping["id_to_label"].items()}
    class_names = [id_to_label[i] for i in range(NUM_CLASSES)]
    healthy_id = int(label_mapping["label_to_id"]["Healthy"])

    df_test = df_meta[df_meta["split"] == "test"].reset_index(drop=True)
    assert len(df_test) > 0 and df_test["label_id"].nunique() == NUM_CLASSES
    assert resolve_img_path(df_test.iloc[0]["resized_path"], IMAGES_224_DIR).exists(), "Thiếu ảnh 224x224!"

    npz = np.load(FEATURES_PCA_NPZ, allow_pickle=False)
    X_test_pca = npz["X_test"].astype(np.float32)
    y_test_pca = npz["y_test"].astype(np.int64)
    md5_train = npz["md5_train"].tolist()
    md5_val = npz["md5_val"].tolist()
    md5_test = npz["md5_test"].tolist()
    npz.close()

    assert df_test["md5"].tolist() == md5_test, "Thứ tự hoặc nội dung MD5 tập Test không khớp features_pca.npz!"
    assert df_test["label_id"].to_numpy(dtype=np.int64).tolist() == y_test_pca.tolist(), "Nhãn y_test không khớp metadata!"
    assert set(md5_test).isdisjoint(set(md5_train) | set(md5_val)), "Phát hiện rò rỉ MD5 vào tập Test!"

    print(f"\n>>> MỞ KHÓA TẬP TEST DUY NHẤT 1 LẦN: {len(df_test):,} ảnh (15 lớp, MD5 disjoint verified)")

    comparison_rows: list[dict[str, Any]] = []
    model_preds: dict[str, np.ndarray] = {}
    model_probs: dict[str, np.ndarray] = {}

    # 1. Đánh giá Classical ML vô địch (Nhánh 1) trên tập Test
    ml_bundle = joblib.load(BEST_CLASSICAL_ML_PATH)
    ml_name = str(ml_bundle["model_name"])
    ml_pipe = ml_bundle["pipeline"]
    _ = ml_pipe.predict(X_test_pca[:8])
    t0_ml = time.perf_counter()
    y_pred_ml = ml_pipe.predict(X_test_pca)
    ml_infer_ms = round(((time.perf_counter() - t0_ml) * 1000.0) / len(X_test_pca), 4)
    ml_metrics = _compute_metrics(y_test_pca, y_pred_ml, healthy_id)
    comparison_rows.append(
        {
            "model_name": ml_name,
            "branch": "Classical ML (ResNet50+PCA)",
            "arch": "SVM_RBF",
            "params_m": float("nan"),
            "infer_ms_per_img": ml_infer_ms,
            **ml_metrics,
        }
    )
    model_preds[ml_name] = y_pred_ml

    # 2. Đánh giá 3 kiến trúc Deep Learning đại diện từ GĐ 4 trên cùng tập Test
    _, eval_tf = build_transforms(None)
    ds_test = WheatDLDataset(df_test["resized_path"].tolist(), df_test["label_id"].tolist(), eval_tf, IMAGES_224_DIR)
    loader_kwargs: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False, **loader_kwargs)

    best_by_arch = stage4_report["best_by_arch"]
    dl_meta_by_name: dict[str, dict[str, Any]] = {}
    for arch, info in best_by_arch.items():
        exp_id = str(info["exp_id"])
        ckpt_path = PROJECT_ROOT / str(info["checkpoint_path"])
        model, _ = load_dl_checkpoint(ckpt_path, device)
        params_m = count_params_millions(model)
        y_pred_dl, y_prob_dl, infer_ms_dl = _evaluate_dl_on_test(model, test_loader, device)
        dl_metrics = _compute_metrics(y_test_pca, y_pred_dl, healthy_id)
        comparison_rows.append(
            {
                "model_name": exp_id,
                "branch": "Deep Learning (Fine-tuned)",
                "arch": arch,
                "params_m": params_m,
                "infer_ms_per_img": infer_ms_dl,
                **dl_metrics,
            }
        )
        model_preds[exp_id] = y_pred_dl
        model_probs[exp_id] = y_prob_dl
        dl_meta_by_name[exp_id] = {"arch": arch, "ckpt_path": str(ckpt_path)}
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df_comp = pd.DataFrame(comparison_rows).sort_values(
        ["test_macro_f1", "test_accuracy"], ascending=False
    ).reset_index(drop=True)
    df_comp.to_csv(FINAL_TEST_COMPARISON_CSV, index=False, encoding="utf-8")

    # 3. Phân tích mô hình vô địch toàn cuộc
    champ_row = df_comp.iloc[0]
    champ_name = str(champ_row["model_name"])
    champ_arch = str(champ_row["arch"])
    y_pred_champ = model_preds[champ_name]
    y_prob_champ = model_probs[champ_name]

    cls_rep = classification_report(
        y_test_pca,
        y_pred_champ,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = []
    for i, cname in enumerate(class_names):
        m = cls_rep[cname]
        per_class_rows.append(
            {
                "label_id": i,
                "label_name": cname,
                "test_support": int(m["support"]),
                "precision": round(float(m["precision"]), 4),
                "recall": round(float(m["recall"]), 4),
                "f1_score": round(float(m["f1-score"]), 4),
            }
        )
    df_per_class = pd.DataFrame(per_class_rows).sort_values("f1_score", ascending=True).reset_index(drop=True)
    df_per_class.to_csv(PER_CLASS_METRICS_CSV, index=False, encoding="utf-8")

    cm_raw = confusion_matrix(y_test_pca, y_pred_champ, labels=list(range(NUM_CLASSES)))
    cm_norm = 100.0 * cm_raw.astype(np.float64) / np.maximum(cm_raw.sum(axis=1, keepdims=True), 1)
    cm_ml_raw = confusion_matrix(y_test_pca, y_pred_ml, labels=list(range(NUM_CLASSES)))
    cm_ml_norm = 100.0 * cm_ml_raw.astype(np.float64) / np.maximum(cm_ml_raw.sum(axis=1, keepdims=True), 1)

    # Khép vòng lập luận GĐ 2 -> GĐ 3 ML -> GĐ 5 DL
    top5_g2 = decisions["decision_4_unsupervised_hard_pairs_hypothesis"]["top5_confused_pairs"]
    closed_loop_pairs = []
    for item in top5_g2:
        ca, cb = item["class_a"], item["class_b"]
        ia, ib = int(label_mapping["label_to_id"][ca]), int(label_mapping["label_to_id"][cb])
        ml_err_cnt = int(cm_ml_raw[ia, ib] + cm_ml_raw[ib, ia])
        dl_err_cnt = int(cm_raw[ia, ib] + cm_raw[ib, ia])
        closed_loop_pairs.append(
            {
                "pair": item["pair"],
                "g2_knn15_overlap_pct": item["knn15_sym_overlap_pct"],
                "ml_test_total_err": ml_err_cnt,
                "ml_test_a_to_b_pct": round(float(cm_ml_norm[ia, ib]), 2),
                "ml_test_b_to_a_pct": round(float(cm_ml_norm[ib, ia]), 2),
                "dl_test_total_err": dl_err_cnt,
                "dl_test_a_to_b_pct": round(float(cm_norm[ia, ib]), 2),
                "dl_test_b_to_a_pct": round(float(cm_norm[ib, ia]), 2),
            }
        )

    # Nạp lại mô hình vô địch để đo single-image latency & vẽ Grad-CAM
    champ_ckpt = Path(dl_meta_by_name[champ_name]["ckpt_path"])
    champ_model, _ = load_dl_checkpoint(champ_ckpt, device)
    single_img_latency_ms = _measure_single_image_latency_ms(champ_model, ds_test, device)
    correct_cases, error_cases = _select_gradcam_cases(
        y_test_pca, y_pred_champ, y_prob_champ, class_names, top5_g2, healthy_id
    )
    saved_figs = _plot_stage5_figures(
        df_comp=df_comp,
        cm_norm=cm_norm,
        class_names=class_names,
        champ_model=champ_model,
        champ_arch=champ_arch,
        champ_name=champ_name,
        ds_test=ds_test,
        correct_cases=correct_cases,
        error_cases=error_cases,
        device=device,
    )

    del champ_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    stage5_report = {
        "random_seed": RANDOM_SEED,
        "test_set_count": int(len(df_test)),
        "champion_overall": {
            "model_name": champ_name,
            "arch": champ_arch,
            "params_m": float(champ_row["params_m"]),
            "test_macro_f1": float(champ_row["test_macro_f1"]),
            "test_accuracy": float(champ_row["test_accuracy"]),
            "test_macro_precision": float(champ_row["test_macro_precision"]),
            "test_macro_recall": float(champ_row["test_macro_recall"]),
            "test_weighted_f1": float(champ_row["test_weighted_f1"]),
            "batch_infer_ms_per_img": float(champ_row["infer_ms_per_img"]),
            "single_image_latency_ms": single_img_latency_ms,
            "fn_to_healthy_count": int(champ_row["fn_to_healthy_count"]),
            "fn_to_healthy_rate_pct": float(champ_row["fn_to_healthy_rate_pct"]),
        },
        "ml_vs_dl_gain": {
            "ml_model": ml_name,
            "ml_test_macro_f1": float(ml_metrics["test_macro_f1"]),
            "ml_test_accuracy": float(ml_metrics["test_accuracy"]),
            "macro_f1_gain": round(float(champ_row["test_macro_f1"]) - float(ml_metrics["test_macro_f1"]), 4),
            "accuracy_gain": round(float(champ_row["test_accuracy"]) - float(ml_metrics["test_accuracy"]), 4),
            "ml_fn_to_healthy_count": int(ml_metrics["fn_to_healthy_count"]),
            "dl_fn_to_healthy_count": int(champ_row["fn_to_healthy_count"]),
        },
        "metric_justification": {
            "primary_metric": "Macro F1",
            "reason_macro_f1": "Dữ liệu 15 lớp mất cân bằng 7.85x (Yellow Rust 1,351 vs Stem Fly 172); Macro F1 tính trọng số bằng nhau cho mỗi lớp nên không bị che khuất bởi các lớp đa số.",
            "why_not_iou": "IoU (Intersection over Union) chỉ dùng cho bài toán Object Detection (bounding box) hoặc Semantic Segmentation (pixel mask). Bài toán này là Image Classification cấp ảnh (1 nhãn/ảnh), không có box/mask ground-truth.",
        },
        "final_test_comparison": comparison_rows,
        "worst_5_classes_on_test": df_per_class.head(5).to_dict(orient="records"),
        "best_5_classes_on_test": df_per_class.tail(5).iloc[::-1].to_dict(orient="records"),
        "closed_loop_hard_pairs_g2_to_g5": closed_loop_pairs,
        "gradcam_cases": {"correct": correct_cases, "errors": error_cases},
        "saved_figures": saved_figs,
        "zero_leakage_checks": {
            "test_md5_matches_pca_npz": True,
            "test_md5_disjoint_from_train_val": True,
        },
    }
    STAGE5_REPORT_JSON.write_text(json.dumps(stage5_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== BẢNG SO SÁNH CUỐI CÙNG TRÊN TẬP TEST (1,638 ẢNH) ===")
    print(
        df_comp[
            [
                "model_name",
                "branch",
                "params_m",
                "test_macro_f1",
                "test_accuracy",
                "test_macro_precision",
                "test_macro_recall",
                "fn_to_healthy_count",
                "infer_ms_per_img",
            ]
        ].to_string(index=False)
    )
    print("\n=== KHÉP VÒNG GĐ 2 -> ML (GĐ 3) -> DL (GĐ 5) TRÊN TẬP TEST ===")
    print(pd.DataFrame(closed_loop_pairs).to_string(index=False))
    print(f"\nĐã lưu: {FINAL_TEST_COMPARISON_CSV}")
    print(f"Đã lưu: {PER_CLASS_METRICS_CSV}")
    print(f"Đã lưu: {STAGE5_REPORT_JSON}")
    print("HOÀN TẤT GIAI ĐOẠN 5 (ĐÁNH GIÁ TẬP TEST & GRAD-CAM XAI)!")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GĐ 5: Đánh giá tập Test (ML vs DL) & Grad-CAM XAI.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Thiết bị chạy suy luận DL.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader num_workers (mặc định: 4).")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size suy luận trên tập Test (mặc định: 32).")
    return parser


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    run_stage5(device_pref=args.device, num_workers=args.num_workers, batch_size=args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
