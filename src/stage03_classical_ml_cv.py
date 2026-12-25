"""
Giai đoạn 3 (CLI Local): Nhánh 1 — Machine Learning truyền thống (SVM RBF, Random Forest, LightGBM)
với 5-Fold Stratified Cross-Validation & RandomizedSearchCV trên `features_pca.npz` (CHỈ train & val).

Chạy từ thư mục gốc dự án:
    python -m src.stage03_classical_ml_cv
    python -m src.stage03_classical_ml_cv --force-retrain --n-iter 6
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings

from .config import (
    BEST_CLASSICAL_ML_PATH,
    FEATURES_PCA_NPZ,
    FIGURES_DIR,
    LABEL_MAPPING_JSON,
    ML_EXPERIMENT_LOG_CSV,
    MODELS_DIR,
    NUM_CLASSES,
    PROJECT_ROOT,
    RANDOM_SEED,
    STAGE3_REPORT_JSON,
    TABLES_DIR,
    UNSUPERVISED_DECISIONS_JSON,
    configure_utf8_stdio,
    ensure_dirs,
    print_config,
)


def serialize_params(params: dict) -> str:
    """Chuyển dict siêu tham số (kể cả object sklearn như Normalizer) sang chuỗi JSON sạch."""
    clean = {}
    for k, v in params.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            clean[k] = v
        else:
            clean[k] = repr(v)
    return json.dumps(clean, ensure_ascii=False)


def run_stage3(force_retrain: bool, n_iter: int) -> None:
    """Thực thi trọn vẹn Giai đoạn 3 ở chế độ headless CLI."""
    import matplotlib

    matplotlib.use("Agg")
    import joblib
    import lightgbm as lgb
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
    from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import Normalizer
    from sklearn.svm import SVC

    from .seed import seed_everything

    warnings.filterwarnings("ignore", category=UserWarning)

    ensure_dirs()
    seed_everything(RANDOM_SEED)
    print_config()

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300

    # Đọc đặc trưng PCA từ GĐ 2 — CHỈ nạp train và val, TUYỆT ĐỐI phong tỏa test
    assert FEATURES_PCA_NPZ.exists(), f"Thiếu {FEATURES_PCA_NPZ}. Hãy chạy xong GĐ 2 trước!"
    assert LABEL_MAPPING_JSON.exists(), f"Thiếu {LABEL_MAPPING_JSON}. Hãy chạy xong GĐ 1 trước!"
    assert UNSUPERVISED_DECISIONS_JSON.exists(), f"Thiếu {UNSUPERVISED_DECISIONS_JSON}. Hãy chạy xong GĐ 2 trước!"

    npz = np.load(FEATURES_PCA_NPZ, allow_pickle=False)
    X_train = npz["X_train"].astype(np.float32)
    y_train = npz["y_train"].astype(np.int64)
    X_val = npz["X_val"].astype(np.float32)
    y_val = npz["y_val"].astype(np.int64)
    md5_train = npz["md5_train"]
    md5_val = npz["md5_val"]
    n_comp_95 = int(npz["n_components_95"])
    cum_var_95 = float(npz["cumulative_variance_95"])
    npz.close()

    assert set(md5_train.tolist()).isdisjoint(set(md5_val.tolist())), "Phát hiện rò rỉ MD5 giữa train và val!"
    assert len(np.unique(y_train)) == NUM_CLASSES and len(np.unique(y_val)) == NUM_CLASSES
    assert np.isfinite(X_train).all() and np.isfinite(X_val).all()

    label_mapping = json.loads(LABEL_MAPPING_JSON.read_text(encoding="utf-8"))
    id_to_label = {int(k): v for k, v in label_mapping["id_to_label"].items()}
    class_names = [id_to_label[i] for i in range(NUM_CLASSES)]
    healthy_id = label_mapping["label_to_id"]["Healthy"]

    g2_decisions = json.loads(UNSUPERVISED_DECISIONS_JSON.read_text(encoding="utf-8"))
    top3_g2_pairs = g2_decisions["decision_4_unsupervised_hard_pairs_hypothesis"]["top3_confused_pairs"]

    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scoring = {"f1_macro": "f1_macro", "accuracy": "accuracy"}

    print(f"\nĐã nạp features_pca.npz (PCA {n_comp_95} chiều, giữ {cum_var_95 * 100:.2f}% phương sai):")
    print(f"  X_train : {X_train.shape} | y_train: {y_train.shape}")
    print(f"  X_val   : {X_val.shape}   | y_val  : {y_val.shape}")
    print("  X_test  : PHONG TỎA (không nạp vào bộ nhớ ở GĐ 3)")
    print(f"  CPU cores: {os.cpu_count()} | force_retrain={force_retrain} | n_iter={n_iter}")

    all_model_summaries: list[dict] = []
    all_cv_candidate_rows: list[dict] = []
    fitted_models: dict[str, Pipeline] = {}
    val_predictions: dict[str, np.ndarray] = {}

    def run_cv_and_evaluate(
        model_name: str,
        model_family: str,
        pipeline: Pipeline,
        param_distributions,
        search_n_jobs: int,
    ) -> dict:
        ckpt_json = TABLES_DIR / f"03_ckpt_{model_name}.json"
        ckpt_model = MODELS_DIR / f"03_ckpt_{model_name}.joblib"

        if (not force_retrain) and ckpt_json.exists() and ckpt_model.exists():
            saved = json.loads(ckpt_json.read_text(encoding="utf-8"))
            est = joblib.load(ckpt_model)
            summary = saved["summary"]
            all_model_summaries.append(summary)
            all_cv_candidate_rows.extend(saved["candidates"])
            fitted_models[model_name] = est
            val_predictions[model_name] = est.predict(X_val)
            print(
                f"[RESUME CHECKPOINT] Đã nạp sẵn {model_name}: "
                f"CV Macro F1 = {summary['cv_macro_f1_mean']:.4f} ± {summary['cv_macro_f1_std']:.4f} | "
                f"Val Macro F1 = {summary['val_macro_f1']:.4f}"
            )
            return summary

        print("=" * 78)
        print(f"HUẤN LUYỆN & LỌC THAM SỐ: {model_name} ({model_family}) | n_iter={n_iter} × 5-Fold CV")
        print("=" * 78)

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring=scoring,
            refit="f1_macro",
            cv=cv_splitter,
            random_state=RANDOM_SEED,
            n_jobs=search_n_jobs,
            verbose=1,
            return_train_score=True,
        )

        t0 = time.time()
        search.fit(X_train, y_train)
        cv_total_sec = time.time() - t0

        best_idx = int(search.best_index_)
        cv_res = search.cv_results_
        best_estimator = search.best_estimator_

        model_cand_rows = []
        n_cands = len(cv_res["params"])
        for i in range(n_cands):
            row_c = {
                "model_name": model_name,
                "candidate_id": i + 1,
                "params": serialize_params(cv_res["params"][i]),
                "cv_train_macro_f1_mean": round(float(cv_res["mean_train_f1_macro"][i]), 4),
                "cv_val_macro_f1_mean": round(float(cv_res["mean_test_f1_macro"][i]), 4),
                "cv_val_macro_f1_std": round(float(cv_res["std_test_f1_macro"][i]), 4),
                "cv_val_acc_mean": round(float(cv_res["mean_test_accuracy"][i]), 4),
                "cv_val_acc_std": round(float(cv_res["std_test_accuracy"][i]), 4),
                "mean_fit_time_sec": round(float(cv_res["mean_fit_time"][i]), 2),
                "is_best": bool(i == best_idx),
            }
            model_cand_rows.append(row_c)
            all_cv_candidate_rows.append(row_c)

        t_inf = time.time()
        y_val_pred = best_estimator.predict(X_val)
        infer_total_sec = time.time() - t_inf
        infer_ms_per_img = (infer_total_sec * 1000.0) / len(X_val)

        val_acc = float(accuracy_score(y_val, y_val_pred))
        val_macro_prec = float(precision_score(y_val, y_val_pred, average="macro", zero_division=0))
        val_macro_rec = float(recall_score(y_val, y_val_pred, average="macro", zero_division=0))
        val_macro_f1 = float(f1_score(y_val, y_val_pred, average="macro", zero_division=0))
        val_weighted_f1 = float(f1_score(y_val, y_val_pred, average="weighted", zero_division=0))

        summary = {
            "model_name": model_name,
            "model_family": model_family,
            "n_cv_candidates": n_cands,
            "cv_train_macro_f1_mean": round(float(cv_res["mean_train_f1_macro"][best_idx]), 4),
            "cv_macro_f1_mean": round(float(cv_res["mean_test_f1_macro"][best_idx]), 4),
            "cv_macro_f1_std": round(float(cv_res["std_test_f1_macro"][best_idx]), 4),
            "cv_accuracy_mean": round(float(cv_res["mean_test_accuracy"][best_idx]), 4),
            "cv_accuracy_std": round(float(cv_res["std_test_accuracy"][best_idx]), 4),
            "cv_search_time_sec": round(cv_total_sec, 1),
            "refit_time_sec": round(float(search.refit_time_), 2),
            "val_accuracy": round(val_acc, 4),
            "val_macro_precision": round(val_macro_prec, 4),
            "val_macro_recall": round(val_macro_rec, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "val_weighted_f1": round(val_weighted_f1, 4),
            "val_infer_ms_per_img": round(infer_ms_per_img, 4),
            "best_params": serialize_params(search.best_params_),
        }

        joblib.dump(best_estimator, ckpt_model, compress=3)
        ckpt_json.write_text(
            json.dumps({"summary": summary, "candidates": model_cand_rows}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        all_model_summaries.append(summary)
        fitted_models[model_name] = best_estimator
        val_predictions[model_name] = y_val_pred

        print(f"\n>>> KẾT QUẢ {model_name}:")
        print(f"    Best Params        : {summary['best_params']}")
        print(f"    5-Fold CV Macro F1 : {summary['cv_macro_f1_mean']:.4f} ± {summary['cv_macro_f1_std']:.4f}")
        print(f"    Val Macro F1       : {summary['val_macro_f1']:.4f} | Val Accuracy: {summary['val_accuracy']:.4f}")
        print(f"    CV time / Refit    : {summary['cv_search_time_sec']}s / {summary['refit_time_sec']}s | Infer: {summary['val_infer_ms_per_img']:.3f} ms/ảnh")
        print(f"    Checkpoint đã lưu  : {ckpt_model.name}\n")
        return summary

    # 1. SVM (RBF Kernel)
    svm_pipeline = Pipeline(
        [
            ("prep", Normalizer(norm="l2")),
            (
                "clf",
                SVC(
                    kernel="rbf",
                    class_weight="balanced",
                    cache_size=1000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    svm_param_dist = [
        {
            "prep": [Normalizer(norm="l2")],
            "clf__C": [1.0, 3.0, 10.0, 30.0],
            "clf__gamma": ["scale", 0.5, 1.0, 2.0],
        },
        {
            "prep": ["passthrough"],
            "clf__C": [1.0, 3.0, 10.0],
            "clf__gamma": ["scale"],
        },
    ]
    run_cv_and_evaluate(
        model_name="SVM_RBF",
        model_family="Kernel Margin-based",
        pipeline=svm_pipeline,
        param_distributions=svm_param_dist,
        search_n_jobs=-1,
    )

    # 2. Random Forest
    rf_pipeline = Pipeline(
        [
            (
                "clf",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            )
        ]
    )
    rf_param_dist = {
        "clf__n_estimators": [200, 300],
        "clf__max_depth": [None, 20, 30],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", 0.04],
        "clf__class_weight": ["balanced", "balanced_subsample"],
    }
    run_cv_and_evaluate(
        model_name="RandomForest",
        model_family="Bagging Ensemble",
        pipeline=rf_pipeline,
        param_distributions=rf_param_dist,
        search_n_jobs=1,
    )

    # 3. LightGBM
    lgbm_pipeline = Pipeline(
        [
            (
                "clf",
                lgb.LGBMClassifier(
                    objective="multiclass",
                    num_class=NUM_CLASSES,
                    class_weight="balanced",
                    max_bin=63,
                    subsample_freq=1,
                    force_col_wise=True,
                    verbosity=-1,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            )
        ]
    )
    lgbm_param_dist = {
        "clf__n_estimators": [120, 180, 240],
        "clf__learning_rate": [0.05, 0.08, 0.12],
        "clf__num_leaves": [15, 31],
        "clf__min_child_samples": [20, 35, 50],
        "clf__colsample_bytree": [0.08, 0.12, 0.18],
        "clf__subsample": [0.8],
        "clf__reg_lambda": [1.0, 5.0],
    }
    run_cv_and_evaluate(
        model_name="LightGBM",
        model_family="Gradient Boosting (Leaf-wise)",
        pipeline=lgbm_pipeline,
        param_distributions=lgbm_param_dist,
        search_n_jobs=1,
    )

    # -------------------------------------------------------------------------
    # Tổng hợp kết quả, lưu Best Classical ML & vẽ biểu đồ
    # -------------------------------------------------------------------------
    df_ml_log = pd.DataFrame(all_model_summaries).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    df_ml_log.to_csv(ML_EXPERIMENT_LOG_CSV, index=False, encoding="utf-8")

    df_cv_all = pd.DataFrame(all_cv_candidate_rows)
    cv_all_csv = TABLES_DIR / "03_ml_cv_all_candidates.csv"
    df_cv_all.to_csv(cv_all_csv, index=False, encoding="utf-8")

    print("\n=== BẢNG SO SÁNH NHÁNH 1 — MACHINE LEARNING TRUYỀN THỐNG ===")
    print(
        df_ml_log[
            [
                "model_name",
                "model_family",
                "cv_macro_f1_mean",
                "cv_macro_f1_std",
                "cv_accuracy_mean",
                "val_macro_f1",
                "val_accuracy",
                "val_weighted_f1",
                "cv_search_time_sec",
                "val_infer_ms_per_img",
            ]
        ].to_string(index=False)
    )

    best_row = df_ml_log.iloc[0]
    best_model_name = str(best_row["model_name"])
    best_model = fitted_models[best_model_name]
    y_val_pred_best = val_predictions[best_model_name]

    best_bundle = {
        "model_name": best_model_name,
        "model_family": str(best_row["model_family"]),
        "pipeline": best_model,
        "best_params": json.loads(best_row["best_params"]),
        "val_macro_f1": float(best_row["val_macro_f1"]),
        "val_accuracy": float(best_row["val_accuracy"]),
        "feature_source": "outputs/features/features_pca.npz",
        "n_features": int(X_train.shape[1]),
        "class_names": class_names,
        "random_seed": RANDOM_SEED,
    }
    joblib.dump(best_bundle, BEST_CLASSICAL_ML_PATH, compress=3)
    model_mb = BEST_CLASSICAL_ML_PATH.stat().st_size / (1024 * 1024)
    print(f"\n>>> MÔ HÌNH VÔ ĐỊCH NHÁNH 1: {best_model_name} (Val Macro F1 = {best_row['val_macro_f1']:.4f} | Val Acc = {best_row['val_accuracy']:.4f})")
    print(f"    Đã lưu: {BEST_CLASSICAL_ML_PATH} ({model_mb:.2f} MB)")

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(df_ml_log))
    w = 0.26
    b1 = ax.bar(
        x - w,
        df_ml_log["cv_macro_f1_mean"],
        yerr=df_ml_log["cv_macro_f1_std"],
        capsize=4,
        width=w,
        color="#4c72b0",
        label="5-Fold CV Macro F1 (Mean ± Std)",
    )
    b2 = ax.bar(x, df_ml_log["val_macro_f1"], width=w, color="#dd8452", label="Val Macro F1")
    b3 = ax.bar(x + w, df_ml_log["val_accuracy"], width=w, color="#55a868", label="Val Accuracy")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n({f})" for n, f in zip(df_ml_log["model_name"], df_ml_log["model_family"])])
    ax.set_ylim(0, min(1.05, float(df_ml_log[["cv_macro_f1_mean", "val_macro_f1", "val_accuracy"]].max().max()) + 0.14))
    ax.set_ylabel("Điểm đánh giá")
    ax.set_title(f"Nhánh 1 (ML Truyền thống trên PCA {n_comp_95:,}-D) — 5-Fold CV vs Validation", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig1_path = FIGURES_DIR / "03_ml_cv_vs_val_comparison.png"
    plt.savefig(fig1_path, bbox_inches="tight")
    plt.close("all")
    print(f"Đã lưu: {fig1_path}")

    rep_dict = classification_report(y_val, y_val_pred_best, target_names=class_names, output_dict=True, zero_division=0)
    per_class_rows = []
    for cid, cname in enumerate(class_names):
        m = rep_dict[cname]
        per_class_rows.append(
            {
                "label_id": cid,
                "label_name": cname,
                "val_support": int(m["support"]),
                "precision": round(float(m["precision"]), 4),
                "recall": round(float(m["recall"]), 4),
                "f1_score": round(float(m["f1-score"]), 4),
            }
        )
    df_val_per_class = pd.DataFrame(per_class_rows).sort_values("f1_score", ascending=True).reset_index(drop=True)
    per_class_val_csv = TABLES_DIR / "03_best_ml_val_per_class.csv"
    df_val_per_class.to_csv(per_class_val_csv, index=False, encoding="utf-8")

    cm_val = confusion_matrix(y_val, y_val_pred_best, labels=list(range(NUM_CLASSES)))
    cm_val_norm = 100.0 * cm_val / np.maximum(cm_val.sum(axis=1, keepdims=True), 1)

    diseased_mask = y_val != healthy_id
    fn_to_healthy_count = int(((y_val != healthy_id) & (y_val_pred_best == healthy_id)).sum())
    fn_to_healthy_rate = round(100.0 * fn_to_healthy_count / int(diseased_mask.sum()), 2)

    plt.figure(figsize=(13.5, 10.5))
    sns.heatmap(
        cm_val_norm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=[f"[{i}] {class_names[i]}" for i in range(NUM_CLASSES)],
        yticklabels=[f"[{i}] {class_names[i]}" for i in range(NUM_CLASSES)],
        cbar_kws={"label": "Tỷ lệ dự đoán theo hàng (%)"},
    )
    plt.title(
        f"Confusion Matrix trên tập Validation — Mô hình ML vô địch: {best_model_name}\n"
        f"Val Macro F1 = {best_row['val_macro_f1']:.4f} | Val Accuracy = {best_row['val_accuracy']:.4f} | "
        f"Bệnh → Healthy = {fn_to_healthy_count}/{int(diseased_mask.sum())} ({fn_to_healthy_rate}%)",
        fontweight="bold",
    )
    plt.xlabel("Nhãn dự đoán")
    plt.ylabel("Nhãn thực tế")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig2_path = FIGURES_DIR / "03_best_ml_val_confusion_matrix.png"
    plt.savefig(fig2_path, bbox_inches="tight")
    plt.close("all")
    print(f"Đã lưu: {fig2_path} và {per_class_val_csv}")

    conf_pairs_val = []
    for i in range(NUM_CLASSES):
        for j in range(i + 1, NUM_CLASSES):
            err_ij = int(cm_val[i, j])
            err_ji = int(cm_val[j, i])
            tot_err = err_ij + err_ji
            if tot_err > 0:
                conf_pairs_val.append(
                    {
                        "pair": f"{class_names[i]} <-> {class_names[j]}",
                        "a_pred_b": err_ij,
                        "b_pred_a": err_ji,
                        "total_misclassified": tot_err,
                        "a_to_b_row_pct": round(float(cm_val_norm[i, j]), 2),
                        "b_to_a_row_pct": round(float(cm_val_norm[j, i]), 2),
                    }
                )
    df_val_conf_pairs = (
        pd.DataFrame(conf_pairs_val).sort_values("total_misclassified", ascending=False).reset_index(drop=True)
    )
    val_conf_csv = TABLES_DIR / "03_best_ml_val_confused_pairs.csv"
    df_val_conf_pairs.to_csv(val_conf_csv, index=False, encoding="utf-8")

    g2_vs_g3_check = []
    for item in top3_g2_pairs:
        ca, cb = item["class_a"], item["class_b"]
        ia, ib = label_mapping["label_to_id"][ca], label_mapping["label_to_id"][cb]
        g2_vs_g3_check.append(
            {
                "pair": item["pair"],
                "g2_knn15_overlap_pct": item["knn15_sym_overlap_pct"],
                "g3_val_a_to_b_cnt": int(cm_val[ia, ib]),
                "g3_val_b_to_a_cnt": int(cm_val[ib, ia]),
                "g3_val_a_to_b_pct": round(float(cm_val_norm[ia, ib]), 2),
                "g3_val_b_to_a_pct": round(float(cm_val_norm[ib, ia]), 2),
            }
        )

    stage3_report = {
        "random_seed": RANDOM_SEED,
        "feature_input": {
            "file": "outputs/features/features_pca.npz",
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_features": int(X_train.shape[1]),
            "test_set_touched": False,
        },
        "cv_strategy": "5-Fold StratifiedKFold (shuffle=True, random_state=42) inside sklearn.pipeline.Pipeline, optimized for f1_macro",
        "models_comparison": df_ml_log.to_dict(orient="records"),
        "best_classical_ml": {
            "model_name": best_model_name,
            "model_family": str(best_row["model_family"]),
            "val_macro_f1": float(best_row["val_macro_f1"]),
            "val_accuracy": float(best_row["val_accuracy"]),
            "val_macro_precision": float(best_row["val_macro_precision"]),
            "val_macro_recall": float(best_row["val_macro_recall"]),
            "val_weighted_f1": float(best_row["val_weighted_f1"]),
            "saved_model_path": str(BEST_CLASSICAL_ML_PATH.relative_to(PROJECT_ROOT).as_posix()),
        },
        "val_worst_5_classes": df_val_per_class.head(5).to_dict(orient="records"),
        "val_best_5_classes": df_val_per_class.tail(5).iloc[::-1].to_dict(orient="records"),
        "val_false_negative_to_healthy": {
            "count": fn_to_healthy_count,
            "total_diseased_val": int(diseased_mask.sum()),
            "rate_pct": fn_to_healthy_rate,
        },
        "top10_val_confused_pairs": df_val_conf_pairs.head(10).to_dict(orient="records"),
        "g2_top3_hypothesis_vs_g3_baseline": g2_vs_g3_check,
        "zero_leakage_checks": {
            "test_set_never_loaded": True,
            "md5_train_val_disjoint": True,
            "pipeline_prevents_fold_leakage": True,
        },
    }
    STAGE3_REPORT_JSON.write_text(json.dumps(stage3_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== 5 LỚP KHÓ NHẤT CỦA MÔ HÌNH ML VÔ ĐỊCH TRÊN TẬP VAL ===")
    print(df_val_per_class.head(5).to_string(index=False))
    print("\n=== ĐỐI CHIẾU TOP 3 CẶP KHÓ TỪ GĐ 2 VỚI LỖI BASELINE GĐ 3 ===")
    print(pd.DataFrame(g2_vs_g3_check).to_string(index=False))
    print(f"\nĐã lưu thành công: {ML_EXPERIMENT_LOG_CSV}")
    print(f"Đã lưu thành công: {STAGE3_REPORT_JSON}")
    print("HOÀN TẤT GIAI ĐOẠN 3 (NHÁNH 1 — MACHINE LEARNING TRUYỀN THỐNG)!")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GĐ 3: Huấn luyện SVM, RandomForest, LightGBM với 5-Fold CV.")
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Bỏ qua checkpoint cũ (03_ckpt_*) và huấn luyện lại toàn bộ từ đầu.",
    )
    parser.add_argument("--n-iter", type=int, default=6, help="Số cấu hình RandomizedSearchCV mỗi mô hình (mặc định: 6).")
    return parser


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    run_stage3(force_retrain=args.force_retrain, n_iter=args.n_iter)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
