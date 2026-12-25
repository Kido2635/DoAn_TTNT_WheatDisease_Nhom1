"""
Giai đoạn 9 (Hướng A — TV1 Lê Minh Đoàn): Đánh giá trên tập Test và điền Bảng 4.1.

- Mô hình vô địch được chọn theo Val Macro F1 (đã ghi ở GĐ 7, 8) TRƯỚC khi mở test,
  test chỉ dùng để báo cáo, không dùng để chọn.
- Mỗi kịch bản được chấm trên tập test của đúng nhánh dữ liệu của nó (ảnh gốc hoặc ảnh SAM).
- Độ đo: Accuracy, Precision/Recall/F1 (macro) + Weighted F1 + độ trễ 1 ảnh (ms).

Đầu ra:
    outputs/tables/09_bang41_test_comparison.csv   (Bảng 4.1)
    outputs/tables/09_per_class_best.csv
    outputs/tables/09_stage9_report.json            (champion, đường dẫn trọng số cho demo)
    outputs/figures/09_bang41_bar.png, 09_confusion_matrix_best.png, 09_sam_effect.png

Chạy từ thư mục gốc dự án:
    python -m src.stage09_test_eval_a
    python -m src.stage09_test_eval_a --smoke      # chấm các mô hình *_smoke
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from .config import (
    CANONICAL_CLASSES,
    FIGURES_DIR,
    METADATA_CSV,
    MODELS_DIR,
    PER_CLASS_A_CSV,
    PROJECT_ROOT,
    STAGE9_REPORT_JSON,
    TABLE41_CSV,
    TABLES_DIR,
    configure_utf8_stdio,
    ensure_dirs,
)
from .eval_a import (
    image_paths,
    latency_torch_ms,
    latency_yolo_ms,
    macro_metrics,
    pick_device,
    predict_torch,
    predict_yolo,
)

ROW_ORDER = [
    ("yolo_baseline_orig", "1. YOLO-cls (Baseline)"),
    ("yolo_tuned_orig", "2. YOLO-cls (Tuned)"),
    ("yolo_tuned_sam", "3. YOLO-cls (Tuned)"),
    ("effnet_baseline_orig", "4. EfficientNet-B0 (Baseline)"),
    ("effnet_tuned_orig", "5. EfficientNet-B0 (Tuned)"),
    ("effnet_tuned_sam", "6. EfficientNet-B0 (Tuned)"),
    ("yolo_baseline_sam", "Phụ. YOLO-cls (Baseline)"),
    ("effnet_baseline_sam", "Phụ. EfficientNet-B0 (Baseline)"),
]
VARIANT_VI = {"orig": "Ảnh gốc", "sam": "Ảnh qua SAM"}


def _resolve(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else PROJECT_ROOT / q


def _collect(smoke: bool) -> list[dict]:
    rows = []
    for f in sorted(TABLES_DIR.glob("07_ckpt_*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        rows.append({**s, "kind": "yolo"})
    for f in sorted(TABLES_DIR.glob("08_ckpt_*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))["summary"]
        tag = s["exp_id"]
        variant = "sam" if "_sam" in tag else "orig"
        config = "baseline" if "baseline" in tag else "tuned"
        rows.append({**s, "kind": "torch", "variant": variant, "config": config})
    return [r for r in rows if r["exp_id"].endswith("_smoke") == smoke]


def _plot(df, y_true, y_best, best_label: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import confusion_matrix

    # Bảng 4.1 dạng cột
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(df))
    w = 0.2
    for k, col in enumerate(["test_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1"]):
        ax.bar(x + (k - 1.5) * w, df[col], w, label=col.replace("test_", ""))
    ax.set_xticks(x, [f"{a}\n{b}" for a, b in zip(df["kich_ban"], df["du_lieu"])], fontsize=7)
    ax.set_ylim(max(0.0, float(df[["test_accuracy", "test_macro_f1"]].min().min()) - 0.1), 1.0)
    ax.legend(fontsize=8, ncol=4)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("So sánh các kịch bản trên tập Test")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_bang41_bar.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Ma trận nhầm lẫn (chuẩn hoá theo hàng) của mô hình vô địch
    cm = confusion_matrix(y_true, y_best, labels=list(range(len(CANONICAL_CLASSES))), normalize="true")
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CANONICAL_CLASSES)), CANONICAL_CLASSES, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(CANONICAL_CLASSES)), CANONICAL_CLASSES, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] >= 0.01:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(f"Ma trận nhầm lẫn trên Test: {best_label}")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_confusion_matrix_best.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Tác động của SAM: Tuned ảnh gốc vs Tuned ảnh SAM cho từng họ mô hình
    sub = df[df["config"] == "tuned"]
    fams = [f for f in ["YOLO-cls", "CNN"] if f in set(sub["model_family"])]
    if fams:
        fig, ax = plt.subplots(figsize=(6, 4))
        for k, v in enumerate(["orig", "sam"]):
            vals = [float(sub[(sub["model_family"] == f) & (sub["variant"] == v)]["test_macro_f1"].max() or 0) for f in fams]
            ax.bar(np.arange(len(fams)) + (k - 0.5) * 0.35, vals, 0.35, label=VARIANT_VI[v])
        ax.set_xticks(range(len(fams)), fams)
        ax.set_ylabel("Macro F1 (Test)")
        ax.set_title("Tác động của tiền xử lý SAM (cấu hình Tuned)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "09_sam_effect.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def run_stage9(device_pref: str, smoke: bool) -> None:
    import pandas as pd
    from sklearn.metrics import classification_report

    ensure_dirs()
    device = pick_device(device_pref)
    df_meta = pd.read_csv(METADATA_CSV)
    df_test = df_meta[df_meta["split"] == "test"].reset_index(drop=True)
    if smoke:
        # Chạy thử: SAM có thể mới xử lý một phần ảnh -> chỉ chấm ảnh đã có ở cả hai nhánh
        from .config import IMAGES_224_SAM_DIR
        from .dl_models import resolve_img_path

        ok = df_test["resized_path"].map(lambda p: resolve_img_path(p, IMAGES_224_SAM_DIR).exists())
        df_test = df_test[ok].reset_index(drop=True)
    y_true = df_test["label_id"].to_numpy()
    exps = _collect(smoke)
    assert exps, "Chưa có mô hình nào từ GĐ 7/8. Hãy train trước."

    if STAGE9_REPORT_JSON.exists() and not smoke:
        print("[CẢNH BÁO] Tập test đã được mở trước đó. Kết quả lần này ghi đè, nhớ nêu trong báo cáo nếu có thay đổi.")

    # Chọn vô địch theo VAL trước khi nhìn test
    champion = max(exps, key=lambda s: s["val_macro_f1"])
    print(f"[CHAMPION theo Val Macro F1] {champion['exp_id']} = {champion['val_macro_f1']:.4f}")

    order = {k: i for i, (k, _) in enumerate(ROW_ORDER)}
    labels = dict(ROW_ORDER)
    rows, preds = [], {}
    for s in sorted(exps, key=lambda s: order.get(s["exp_id"].replace("_smoke", ""), 99)):
        exp_id = s["exp_id"]
        ckpt = _resolve(s["checkpoint_path"])
        paths = image_paths(df_test, s["variant"])
        t0 = time.time()
        if s["kind"] == "yolo":
            y_pred, _ = predict_yolo(ckpt, paths, device)
            lat = latency_yolo_ms(ckpt, paths, device)
        else:
            y_pred, _ = predict_torch(ckpt, paths, device)
            lat = latency_torch_ms(ckpt, paths, device)
        preds[exp_id] = y_pred
        m = macro_metrics(y_true, y_pred, "test")
        base = exp_id.replace("_smoke", "")
        rows.append({
            "exp_id": exp_id,
            "kich_ban": labels.get(base, base),
            "du_lieu": VARIANT_VI[s["variant"]],
            "model_family": s.get("model_family", "CNN" if s["kind"] == "torch" else "YOLO-cls"),
            "config": s["config"],
            "variant": s["variant"],
            "val_macro_f1": s["val_macro_f1"],
            **m,
            "latency_ms_per_img": lat,
            "is_champion_by_val": exp_id == champion["exp_id"],
        })
        print(f"  {exp_id:28s} test F1={m['test_macro_f1']:.4f} acc={m['test_accuracy']:.4f} | {lat:.2f} ms/ảnh | {time.time() - t0:.0f}s")

    df = pd.DataFrame(rows)
    suffix = "_smoke" if smoke else ""
    df.to_csv(TABLE41_CSV.with_name(TABLE41_CSV.stem + suffix + ".csv"), index=False, encoding="utf-8-sig")

    y_best = preds[champion["exp_id"]]
    rep = classification_report(y_true, y_best, labels=list(range(len(CANONICAL_CLASSES))),
                                target_names=list(CANONICAL_CLASSES), output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(4).to_csv(PER_CLASS_A_CSV.with_name(PER_CLASS_A_CSV.stem + suffix + ".csv"), encoding="utf-8-sig")

    if not smoke:
        best_label = f"{dict(ROW_ORDER).get(champion['exp_id'], champion['exp_id'])} – {VARIANT_VI[champion['variant']]}"
        _plot(df, y_true, y_best, best_label)
        ext = ".pt" if champion["kind"] == "yolo" else ".pth"
        best_path = MODELS_DIR / f"best_model_A{ext}"
        shutil.copy2(_resolve(champion["checkpoint_path"]), best_path)
        report = {
            "test_opened_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_test": int(len(df_test)),
            "selection_rule": "Champion = Val Macro F1 cao nhất (chọn trước khi mở test)",
            "champion": {
                "exp_id": champion["exp_id"],
                "kind": champion["kind"],
                "variant": champion["variant"],
                "val_macro_f1": champion["val_macro_f1"],
                "weights": best_path.relative_to(PROJECT_ROOT).as_posix() if best_path.is_relative_to(PROJECT_ROOT) else str(best_path),
            },
            "table41": rows,
        }
        STAGE9_REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("\n[GĐ 9 XONG]\n" + df[["kich_ban", "du_lieu", "test_accuracy", "test_macro_precision",
                                  "test_macro_recall", "test_macro_f1", "latency_ms_per_img"]].to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GĐ 9: Đánh giá Test, điền Bảng 4.1, chọn mô hình cho demo.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--smoke", action="store_true", help="Chấm các mô hình *_smoke (chạy thử).")
    return p


def main() -> int:
    configure_utf8_stdio()
    a = build_parser().parse_args()
    run_stage9(a.device, a.smoke)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
