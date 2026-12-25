"""
Giai đoạn 1 (CLI Local): Làm sạch dữ liệu, khử trùng MD5, kiểm tra near-duplicate dHash,
chuẩn hóa 15 lớp, resize 224x224 RGB và chia tập Group-Aware Stratified 70/15/15.

Chạy từ thư mục gốc dự án:
    python -m src.stage01_data_prep
    python -m src.stage01_data_prep --workers 8 --skip-tar
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .config import (
    CANONICAL_CLASSES,
    CLEANING_SUMMARY_CSV,
    IGNORED_DIR_NAMES,
    IMAGE_SIZE,
    IMAGES_224_DIR,
    IMAGES_224_TAR,
    LABEL_MAPPING_JSON,
    METADATA_CSV,
    NUM_CLASSES,
    ORIGINAL_VS_NEW_SPLIT_CSV,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    RAW_DATA_DIR,
    REMOVED_FILES_LOG_CSV,
    SPLIT_RATIOS,
    SPLIT_SUMMARY_CSV,
    STAGE1_REPORT_JSON,
    VALID_IMAGE_EXTENSIONS,
    configure_utf8_stdio,
    ensure_dirs,
    print_config,
)

SLUG_TO_CANONICAL = {name.lower().replace(" ", "_"): name for name in CANONICAL_CLASSES}
CANONICAL_TO_SLUG = {name: name.lower().replace(" ", "_") for name in CANONICAL_CLASSES}
LABEL_TO_ID = {name: idx for idx, name in enumerate(CANONICAL_CLASSES)}
ID_TO_LABEL = {idx: name for idx, name in enumerate(CANONICAL_CLASSES)}


def normalize_class_name(raw_folder_name: str) -> str:
    """Chuẩn hóa tên thư mục lớp bất đồng nhất về 1 trong 15 tên lớp chuẩn."""
    cleaned = raw_folder_name.strip().lower()
    cleaned = re.sub(r"[\s\-]+", "_", cleaned)
    cleaned = re.sub(r"(?:_(?:valid|val|test|train))+$", "", cleaned).strip("_")
    if cleaned not in SLUG_TO_CANONICAL:
        raise ValueError(
            f"Không ánh xạ được thư mục '{raw_folder_name}' (slug='{cleaned}') vào 15 lớp chuẩn."
        )
    return SLUG_TO_CANONICAL[cleaned]


def has_hidden_or_ignored_part(rel_parts: tuple[str, ...]) -> tuple[bool, str]:
    """Phát hiện thư mục/tệp ẩn hoặc rác hệ thống (.ipynb_checkpoints, __MACOSX, .DS_Store...)."""
    for part in rel_parts:
        if part in IGNORED_DIR_NAMES:
            return True, f"ignored_dir:{part}"
        if part.startswith("."):
            return True, f"hidden_item:{part}"
        if part.lower() in {"thumbs.db", "desktop.ini"}:
            return True, f"system_file:{part}"
    return False, ""


def _safe_orig_path(file_path: Path) -> str:
    try:
        return file_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return file_path.relative_to(RAW_DATA_DIR).as_posix()


def run_stage1(
    workers: int,
    jpeg_quality: int,
    dhash_threshold: int,
    skip_tar: bool,
) -> None:
    """Thực thi trọn vẹn Giai đoạn 1 ở chế độ CLI local."""
    import numpy as np
    import pandas as pd
    from PIL import Image, ImageFile, ImageOps
    from sklearn.model_selection import train_test_split
    from tqdm import tqdm

    from .seed import seed_everything

    ImageFile.LOAD_TRUNCATED_IMAGES = False

    ensure_dirs()
    seed_everything(RANDOM_SEED)
    print_config()
    print(f"Workers            : {workers}")
    print(f"JPEG Quality       : {jpeg_quality}")
    print(f"dHash Threshold    : {dhash_threshold}")
    print(f"Skip TAR           : {skip_tar}")

    # Tự kiểm chứng chuẩn hóa tên lớp
    assert normalize_class_name("Black Rust") == "Black Rust"
    assert normalize_class_name("black_rust_test") == "Black Rust"
    assert normalize_class_name("blast_test_valid") == "Blast"
    assert normalize_class_name("Stem fly") == "Stem Fly"
    assert normalize_class_name("Tan spot") == "Tan Spot"
    assert len(LABEL_TO_ID) == NUM_CLASSES == 15

    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu gốc: {RAW_DATA_DIR}")

    # -------------------------------------------------------------------------
    # 1. Quét đệ quy dữ liệu gốc
    # -------------------------------------------------------------------------
    candidates: list[dict] = []
    skipped_logs: list[dict] = []
    raw_folder_mapping: dict[str, str] = {}

    for root, dirs, files in os.walk(RAW_DATA_DIR):
        root_path = Path(root)
        rel_root = root_path.relative_to(RAW_DATA_DIR)

        kept_dirs = []
        for d_name in sorted(dirs):
            is_bad, reason = has_hidden_or_ignored_part((d_name,))
            if is_bad:
                skipped_logs.append(
                    {
                        "rel_path": (rel_root / d_name).as_posix(),
                        "category": "ignored_directory",
                        "reason": reason,
                    }
                )
            else:
                kept_dirs.append(d_name)
        dirs[:] = kept_dirs

        for f_name in sorted(files):
            file_path = root_path / f_name
            rel_path = file_path.relative_to(RAW_DATA_DIR)

            is_bad, reason = has_hidden_or_ignored_part(rel_path.parts)
            if is_bad:
                skipped_logs.append(
                    {
                        "rel_path": rel_path.as_posix(),
                        "category": "hidden_or_system_file",
                        "reason": reason,
                    }
                )
                continue

            if file_path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
                skipped_logs.append(
                    {
                        "rel_path": rel_path.as_posix(),
                        "category": "non_image_file",
                        "reason": f"unsupported_ext:{file_path.suffix.lower() or 'none'}",
                    }
                )
                continue

            if len(rel_path.parts) < 3:
                skipped_logs.append(
                    {
                        "rel_path": rel_path.as_posix(),
                        "category": "unexpected_structure",
                        "reason": "expected_<split>/<class>/<image>",
                    }
                )
                continue

            orig_split = rel_path.parts[0].lower()
            raw_class_folder = rel_path.parts[1]
            canonical_label = normalize_class_name(raw_class_folder)
            raw_folder_mapping[f"{orig_split}/{raw_class_folder}"] = canonical_label

            candidates.append(
                {
                    "idx": len(candidates),
                    "abs_path": file_path,
                    "orig_path": _safe_orig_path(file_path),
                    "orig_split": orig_split,
                    "raw_class_folder": raw_class_folder,
                    "label_name": canonical_label,
                    "label_id": LABEL_TO_ID[canonical_label],
                }
            )

    print(f"\nTổng số tệp ảnh ứng viên quét được : {len(candidates):,}")
    print(f"Tổng số thư mục/tệp rác bị bỏ qua  : {len(skipped_logs):,}")
    print("Phân bố ứng viên theo tập gốc:")
    print(pd.Series([c["orig_split"] for c in candidates]).value_counts().to_string())

    # -------------------------------------------------------------------------
    # 2. Single-pass Verify + MD5 + dHash + Resize 224x224 RGB
    # -------------------------------------------------------------------------
    staging_tmp_dir = PROCESSED_DATA_DIR / "_staging_tmp_224"
    if staging_tmp_dir.exists():
        shutil.rmtree(staging_tmp_dir)
    staging_tmp_dir.mkdir(parents=True, exist_ok=True)

    def compute_dhash_64(img_rgb: Image.Image) -> tuple[np.uint64, str]:
        gray = img_rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.int16)
        diff_bits = (pixels[:, 1:] > pixels[:, :-1]).reshape(-1)
        packed = np.packbits(diff_bits.astype(np.uint8))
        val_int = int.from_bytes(packed.tobytes(), byteorder="big", signed=False)
        return np.uint64(val_int), f"{val_int:016x}"

    def inspect_and_stage_single_image(item: dict) -> dict:
        abs_path: Path = item["abs_path"]
        try:
            raw_bytes = abs_path.read_bytes()
            file_size = len(raw_bytes)
            if file_size == 0:
                return {**item, "status": "corrupt", "error": "zero_byte_file", "file_size": 0}

            md5_hash = hashlib.md5(raw_bytes).hexdigest()

            with Image.open(io.BytesIO(raw_bytes)) as img_check:
                img_check.verify()

            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                orig_mode = img.mode
                channels = len(img.getbands())
                img = ImageOps.exif_transpose(img)
                orig_width, orig_height = img.size
                if orig_width <= 0 or orig_height <= 0:
                    return {
                        **item,
                        "status": "corrupt",
                        "error": f"invalid_dimensions:{orig_width}x{orig_height}",
                        "file_size": file_size,
                    }

                if img.mode == "P" and "transparency" in img.info:
                    img = img.convert("RGBA")
                img_rgb = img if img.mode == "RGB" else img.convert("RGB")

                dhash_u64, dhash_hex = compute_dhash_64(img_rgb)
                img_224 = img_rgb.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)

                tmp_jpg = staging_tmp_dir / f"{item['idx']:06d}.jpg"
                img_224.save(tmp_jpg, format="JPEG", quality=jpeg_quality, subsampling=0)
                resized_bytes = tmp_jpg.stat().st_size

            return {
                **item,
                "status": "ok",
                "error": "",
                "file_size": int(file_size),
                "resized_bytes": int(resized_bytes),
                "tmp_jpg": str(tmp_jpg),
                "md5": md5_hash,
                "dhash_u64": int(dhash_u64),
                "dhash": dhash_hex,
                "orig_width": int(orig_width),
                "orig_height": int(orig_height),
                "channels": int(channels),
                "orig_mode": orig_mode,
            }
        except Exception as exc:
            return {
                **item,
                "status": "corrupt",
                "error": f"{type(exc).__name__}: {exc}",
                "file_size": abs_path.stat().st_size if abs_path.exists() else 0,
            }

    t0 = time.time()
    valid_records: list[dict] = []
    corrupt_logs: list[dict] = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(inspect_and_stage_single_image, item) for item in candidates]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Verify + MD5 + dHash + Resize 224"):
            res = fut.result()
            if res["status"] == "ok":
                valid_records.append(res)
            else:
                corrupt_logs.append(
                    {
                        "rel_path": res["orig_path"],
                        "category": "corrupt_image",
                        "reason": res["error"],
                    }
                )

    df_valid = pd.DataFrame(valid_records)
    df_valid = df_valid.sort_values(
        by=["orig_split", "label_id", "orig_path"], ascending=True
    ).reset_index(drop=True)

    elapsed = time.time() - t0
    raw_total_mb = df_valid["file_size"].sum() / (1024 * 1024)
    print(f"\nHoàn tất trong {elapsed:.1f}s ({len(candidates) / max(elapsed, 1e-6):.1f} ảnh/giây)")
    print(f"Ảnh hợp lệ         : {len(df_valid):,} ({raw_total_mb:.1f} MB)")
    print(f"Ảnh lỗi/hỏng bị loại: {len(corrupt_logs):,}")
    print("\nPhân bố hệ màu gốc (orig_mode):")
    print(df_valid["orig_mode"].value_counts().to_string())

    # -------------------------------------------------------------------------
    # 3. Khử trùng lặp MD5 & Gom nhóm Near-Duplicate bằng dHash
    # -------------------------------------------------------------------------
    md5_by_orig_split = {
        sp: set(df_valid.loc[df_valid["orig_split"] == sp, "md5"])
        for sp in ("train", "valid", "test")
    }
    orig_leakage_audit = {
        "valid_unique_md5": len(md5_by_orig_split["valid"]),
        "test_unique_md5": len(md5_by_orig_split["test"]),
        "train_unique_md5": len(md5_by_orig_split["train"]),
        "overlap_valid_and_test": len(md5_by_orig_split["valid"] & md5_by_orig_split["test"]),
        "overlap_valid_and_train": len(md5_by_orig_split["valid"] & md5_by_orig_split["train"]),
        "overlap_test_and_train": len(md5_by_orig_split["test"] & md5_by_orig_split["train"]),
    }
    print("\n=== KIỂM TOÁN RÒ RỈ MD5 CỦA BỘ DỮ LIỆU GỐC ===")
    for k, v in orig_leakage_audit.items():
        print(f"  {k:<28}: {v:,}")

    dedup_logs: list[dict] = []
    md5_split_counts = df_valid.groupby("md5")["orig_split"].nunique()
    cross_split_leak_md5_groups = int((md5_split_counts > 1).sum())

    md5_label_counts = df_valid.groupby("md5")["label_id"].nunique()
    conflict_md5s = set(md5_label_counts[md5_label_counts > 1].index)
    conflict_mask = df_valid["md5"].isin(conflict_md5s)
    df_conflicts = df_valid[conflict_mask]

    for _, row in df_conflicts.iterrows():
        dedup_logs.append(
            {
                "rel_path": row["orig_path"],
                "category": "duplicate_conflict_label",
                "reason": f"md5={row['md5']}|label={row['label_name']}|orig_split={row['orig_split']}",
            }
        )

    df_no_conflict = df_valid[~conflict_mask].sort_values(
        by=["md5", "orig_path"], ascending=True
    ).reset_index(drop=True)

    dup_mask = df_no_conflict.duplicated(subset=["md5"], keep="first")
    df_dups = df_no_conflict[dup_mask]
    kept_split_by_md5 = df_no_conflict[~dup_mask].set_index("md5")["orig_split"].to_dict()

    cross_split_dup_removed = 0
    within_split_dup_removed = 0
    for _, row in df_dups.iterrows():
        kept_split = kept_split_by_md5[row["md5"]]
        if kept_split != row["orig_split"]:
            cross_split_dup_removed += 1
            cat = "duplicate_cross_split"
        else:
            within_split_dup_removed += 1
            cat = "duplicate_within_split"
        dedup_logs.append(
            {
                "rel_path": row["orig_path"],
                "category": cat,
                "reason": (
                    f"md5={row['md5']}|label={row['label_name']}|"
                    f"orig_split={row['orig_split']}|kept_from={kept_split}"
                ),
            }
        )

    df_clean = df_no_conflict[~dup_mask].sort_values(
        by=["label_id", "md5", "orig_path"], ascending=True
    ).reset_index(drop=True)

    dedup_stats = {
        "valid_before_dedup": int(len(df_valid)),
        "conflict_md5_groups": int(len(conflict_md5s)),
        "conflict_files_removed": int(len(df_conflicts)),
        "same_label_dup_removed": int(len(df_dups)),
        "within_split_dup_removed": int(within_split_dup_removed),
        "cross_split_dup_removed": int(cross_split_dup_removed),
        "cross_split_leak_md5_groups": int(cross_split_leak_md5_groups),
        "clean_unique_images": int(len(df_clean)),
    }

    print("\n=== KẾT QUẢ KHỬ TRÙNG LẶP TUYỆT ĐỐI (MD5) ===")
    for k, v in dedup_stats.items():
        print(f"  {k:<32}: {v:,}")

    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    hashes_u64 = np.array(df_clean["dhash_u64"].tolist(), dtype=np.uint64)
    labels_arr = df_clean["label_id"].to_numpy()
    n_clean = len(df_clean)

    parent = list(range(n_clean))

    def uf_find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def uf_union(a: int, b: int) -> None:
        ra, rb = uf_find(a), uf_find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    exact_dhash_pairs = 0
    near_dhash_pairs = 0
    cross_label_near_pairs = 0

    block_size = 512
    t_dhash = time.time()
    for start in range(0, n_clean, block_size):
        end = min(start + block_size, n_clean)
        h_blk = hashes_u64[start:end]
        h_tail = hashes_u64[start:]
        xor_mat = np.bitwise_xor(h_blk[:, None], h_tail[None, :])
        xor_bytes = xor_mat.view(np.uint8).reshape(end - start, n_clean - start, 8)
        dists = popcount_lut[xor_bytes].sum(axis=2, dtype=np.uint8)

        rows_local, cols_local = np.where(dists <= dhash_threshold)
        for r_loc, c_loc in zip(rows_local, cols_local):
            i = start + int(r_loc)
            j = start + int(c_loc)
            if j <= i:
                continue
            d = int(dists[r_loc, c_loc])
            if d == 0:
                exact_dhash_pairs += 1
            else:
                near_dhash_pairs += 1
            if labels_arr[i] != labels_arr[j]:
                cross_label_near_pairs += 1
            uf_union(i, j)

    root_to_gid: dict[int, int] = {}
    group_ids: list[int] = []
    for i in range(n_clean):
        r = uf_find(i)
        if r not in root_to_gid:
            root_to_gid[r] = len(root_to_gid)
        group_ids.append(root_to_gid[r])

    df_clean["dhash_group"] = group_ids
    group_sizes = df_clean["dhash_group"].value_counts()
    multi_groups = group_sizes[group_sizes > 1]

    dhash_audit = {
        "hamming_threshold": dhash_threshold,
        "exact_dhash_pairs_hamming_0": int(exact_dhash_pairs),
        "near_dhash_pairs_hamming_1_to_4": int(near_dhash_pairs),
        "cross_label_near_pairs": int(cross_label_near_pairs),
        "total_dhash_groups": int(len(group_sizes)),
        "multi_image_near_dup_groups": int(len(multi_groups)),
        "images_in_multi_groups": int(multi_groups.sum()),
        "largest_near_dup_group_size": int(group_sizes.max()) if len(group_sizes) else 0,
    }

    print(f"\n=== KIỂM TRA NEAR-DUPLICATE (dHash <= {dhash_threshold}) TRONG {time.time() - t_dhash:.2f}s ===")
    for k, v in dhash_audit.items():
        print(f"  {k:<34}: {v:,}")

    # -------------------------------------------------------------------------
    # 4. Chia tập Stratified 70/15/15 bảo toàn cụm dHash
    # -------------------------------------------------------------------------
    def stratified_split_with_groups(
        df_in: pd.DataFrame,
        ratios: dict[str, float] = SPLIT_RATIOS,
        seed: int = RANDOM_SEED,
    ) -> tuple[pd.DataFrame, str]:
        df = df_in.copy().reset_index(drop=True)
        assert abs(sum(ratios.values()) - 1.0) < 1e-9

        max_group_size = int(df["dhash_group"].value_counts().max())
        if max_group_size == 1:
            idx_all = df.index.to_numpy()
            y_all = df["label_id"].to_numpy()
            idx_train, idx_temp, _, y_temp = train_test_split(
                idx_all,
                y_all,
                test_size=(ratios["val"] + ratios["test"]),
                stratify=y_all,
                random_state=seed,
            )
            test_share = ratios["test"] / (ratios["val"] + ratios["test"])
            idx_val, idx_test = train_test_split(
                idx_temp,
                test_size=test_share,
                stratify=y_temp,
                random_state=seed,
            )
            df["split"] = ""
            df.loc[idx_train, "split"] = "train"
            df.loc[idx_val, "split"] = "val"
            df.loc[idx_test, "split"] = "test"
            return df, "standard_stratified_split_70_15_15"

        rng = np.random.default_rng(seed)
        split_names = ("train", "val", "test")
        class_totals = df["label_id"].value_counts().to_dict()
        targets = {
            c: {sp: ratios[sp] * cnt for sp in split_names}
            for c, cnt in class_totals.items()
        }
        current = {c: {sp: 0 for sp in split_names} for c in class_totals}

        group_rows: dict[int, list[int]] = defaultdict(list)
        for idx, gid in enumerate(df["dhash_group"].tolist()):
            group_rows[gid].append(idx)

        group_items = []
        for gid, idxs in group_rows.items():
            cls_counts: dict[int, int] = defaultdict(int)
            for i in idxs:
                cls_counts[int(df.at[i, "label_id"])] += 1
            group_items.append((gid, idxs, dict(cls_counts), len(idxs), float(rng.random())))

        group_items.sort(key=lambda x: (-x[3], x[4]))

        assigned_splits = [""] * len(df)
        for _, idxs, cls_counts, _, _ in group_items:
            best_sp = "train"
            best_score = -1e18
            for sp in split_names:
                score = sum(
                    cnt * ((targets[c][sp] - current[c][sp]) / max(targets[c][sp], 1.0))
                    for c, cnt in cls_counts.items()
                )
                if score > best_score:
                    best_score = score
                    best_sp = sp
            for i in idxs:
                assigned_splits[i] = best_sp
            for c, cnt in cls_counts.items():
                current[c][best_sp] += cnt

        df["split"] = assigned_splits
        return df, "group_aware_stratified_split_70_15_15"

    df_meta, split_method_used = stratified_split_with_groups(df_clean, SPLIT_RATIOS, RANDOM_SEED)
    print(f"\nPhương pháp chia tập đã áp dụng: {split_method_used}")

    orig_counts = df_valid["orig_split"].value_counts()
    new_counts = df_meta["split"].value_counts()
    orig_vs_new_rows = []
    for orig_sp, new_sp in [("train", "train"), ("valid", "val"), ("test", "test")]:
        oc = int(orig_counts.get(orig_sp, 0))
        nc = int(new_counts.get(new_sp, 0))
        orig_vs_new_rows.append(
            {
                "split_role": new_sp,
                "original_split_name": orig_sp,
                "original_count_valid_imgs": oc,
                "original_pct": round(100.0 * oc / len(df_valid), 2),
                "new_stratified_count": nc,
                "new_stratified_pct": round(100.0 * nc / len(df_meta), 2),
            }
        )
    df_orig_vs_new = pd.DataFrame(orig_vs_new_rows)
    print("\n=== SO SÁNH CHIA TẬP GỐC VS CHIA TẬP MỚI (70/15/15) ===")
    print(df_orig_vs_new.to_string(index=False))

    df_split_summary = (
        df_meta.pivot_table(
            index=["label_id", "label_name"],
            columns="split",
            values="md5",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
    )
    df_split_summary = df_split_summary[["label_id", "label_name", "train", "val", "test"]]
    df_split_summary["total"] = df_split_summary["train"] + df_split_summary["val"] + df_split_summary["test"]
    df_split_summary["train_pct"] = (100.0 * df_split_summary["train"] / df_split_summary["total"]).round(2)
    df_split_summary["val_pct"] = (100.0 * df_split_summary["val"] / df_split_summary["total"]).round(2)
    df_split_summary["test_pct"] = (100.0 * df_split_summary["test"] / df_split_summary["total"]).round(2)
    df_split_summary["dataset_share_pct"] = (100.0 * df_split_summary["total"] / df_split_summary["total"].sum()).round(2)

    max_row = df_split_summary.loc[df_split_summary["total"].idxmax()]
    min_row = df_split_summary.loc[df_split_summary["total"].idxmin()]
    imbalance_ratio = round(float(max_row["total"] / min_row["total"]), 2)
    print(
        f"\nMất cân bằng sau làm sạch: Max = {max_row['label_name']} ({int(max_row['total'])}) | "
        f"Min = {min_row['label_name']} ({int(min_row['total'])}) | Imbalance Ratio = {imbalance_ratio}x"
    )
    print(df_split_summary.to_string(index=False))

    # -------------------------------------------------------------------------
    # 5. Tổ chức ảnh sạch 224x224, Đóng gói TAR (nếu bật), Xuất báo cáo
    # -------------------------------------------------------------------------
    if IMAGES_224_DIR.exists():
        shutil.rmtree(IMAGES_224_DIR)
    IMAGES_224_DIR.mkdir(parents=True, exist_ok=True)

    resized_rel_paths: list[str] = []
    total_resized_bytes = 0

    for _, row in tqdm(df_meta.iterrows(), total=len(df_meta), desc="Tổ chức ảnh sạch 224x224"):
        slug = CANONICAL_TO_SLUG[row["label_name"]]
        file_name = f"{int(row['label_id']):02d}_{row['md5'][:12]}.jpg"
        rel_resized = (Path("data_processed") / "images_224" / slug / file_name).as_posix()
        resized_rel_paths.append(rel_resized)

        dst_local = IMAGES_224_DIR / slug / file_name
        dst_local.parent.mkdir(parents=True, exist_ok=True)
        tmp_src = Path(row["tmp_jpg"])
        if tmp_src.exists():
            shutil.move(str(tmp_src), str(dst_local))
        elif not dst_local.exists():
            raise FileNotFoundError(f"Không tìm thấy {tmp_src} và chưa có {dst_local}.")
        total_resized_bytes += dst_local.stat().st_size

    if staging_tmp_dir.exists():
        shutil.rmtree(staging_tmp_dir)

    df_meta["resized_path"] = resized_rel_paths

    tar_mb = 0.0
    if not skip_tar:
        t_tar = time.time()
        with tarfile.open(IMAGES_224_TAR, "w") as tar:
            for slug in sorted(CANONICAL_TO_SLUG.values()):
                slug_dir = IMAGES_224_DIR / slug
                if slug_dir.exists():
                    tar.add(slug_dir, arcname=slug)
        tar_mb = round(IMAGES_224_TAR.stat().st_size / (1024 * 1024), 2)
        print(f"Đã đóng gói & lưu {IMAGES_224_TAR.name}: {tar_mb} MB ({time.time() - t_tar:.1f}s)")

    required_cols = [
        "orig_path",
        "resized_path",
        "label_name",
        "label_id",
        "split",
        "orig_width",
        "orig_height",
        "channels",
        "md5",
    ]
    assert all(c in df_meta.columns for c in required_cols), "Thiếu cột bắt buộc trong metadata.csv!"
    assert df_meta["md5"].nunique() == len(df_meta), "Còn MD5 trùng lặp trong metadata.csv!"
    assert df_meta["resized_path"].nunique() == len(df_meta), "Trùng đường dẫn resized_path!"

    md5_tr = set(df_meta.loc[df_meta["split"] == "train", "md5"])
    md5_va = set(df_meta.loc[df_meta["split"] == "val", "md5"])
    md5_te = set(df_meta.loc[df_meta["split"] == "test", "md5"])
    assert md5_tr.isdisjoint(md5_va) and md5_tr.isdisjoint(md5_te) and md5_va.isdisjoint(md5_te), "Rò rỉ MD5!"

    grp_tr = set(df_meta.loc[df_meta["split"] == "train", "dhash_group"])
    grp_va = set(df_meta.loc[df_meta["split"] == "val", "dhash_group"])
    grp_te = set(df_meta.loc[df_meta["split"] == "test", "dhash_group"])
    assert grp_tr.isdisjoint(grp_va) and grp_tr.isdisjoint(grp_te) and grp_va.isdisjoint(grp_te), "Rò rỉ cụm dHash!"

    assert df_meta["label_id"].nunique() == NUM_CLASSES
    for sp in ("train", "val", "test"):
        assert df_meta.loc[df_meta["split"] == sp, "label_id"].nunique() == NUM_CLASSES, f"Thiếu lớp trong {sp}!"

    for _, row in df_meta.sample(n=min(30, len(df_meta)), random_state=RANDOM_SEED).iterrows():
        rel_parts = Path(row["resized_path"]).parts[-2:]
        img_p = IMAGES_224_DIR / Path(*rel_parts)
        assert img_p.exists(), f"Thiếu ảnh: {img_p}"
        with Image.open(img_p) as im:
            assert im.size == IMAGE_SIZE, f"Sai kích thước {img_p}: {im.size}"
            assert im.mode == "RGB", f"Sai hệ màu {img_p}: {im.mode}"

    integrity_checks = {
        "zero_md5_duplicates": True,
        "zero_cross_split_md5_leakage": True,
        "zero_cross_split_dhash_group_leakage": True,
        "all_15_classes_in_all_splits": True,
        "sample_30_images_verified_rgb_224": True,
    }

    meta_export_cols = required_cols + ["orig_split", "orig_mode", "dhash", "dhash_group"]
    df_meta[meta_export_cols].to_csv(METADATA_CSV, index=False, encoding="utf-8")

    label_mapping = {
        "num_classes": NUM_CLASSES,
        "canonical_classes": list(CANONICAL_CLASSES),
        "label_to_id": LABEL_TO_ID,
        "id_to_label": {str(k): v for k, v in ID_TO_LABEL.items()},
        "canonical_to_slug": CANONICAL_TO_SLUG,
        "raw_folder_to_canonical": dict(sorted(raw_folder_mapping.items())),
    }
    LABEL_MAPPING_JSON.write_text(json.dumps(label_mapping, indent=2, ensure_ascii=False), encoding="utf-8")

    all_removed = skipped_logs + corrupt_logs + dedup_logs
    pd.DataFrame(all_removed, columns=["rel_path", "category", "reason"]).to_csv(
        REMOVED_FILES_LOG_CSV, index=False, encoding="utf-8"
    )

    n_ignored_dirs = sum(1 for x in skipped_logs if x["category"] == "ignored_directory")
    n_hidden_files = sum(1 for x in skipped_logs if x["category"] == "hidden_or_system_file")
    n_non_image = sum(1 for x in skipped_logs if x["category"] == "non_image_file")
    n_corrupt = len(corrupt_logs)

    cleaning_rows = [
        {"step": "1. Thư mục ẩn/rác bị bỏ qua (.ipynb_checkpoints, ...)", "count": n_ignored_dirs, "note": "Loại ngay khi quét đệ quy"},
        {"step": "2. Tệp ẩn / tệp hệ thống bị bỏ qua", "count": n_hidden_files, "note": ".DS_Store, Thumbs.db, ..."},
        {"step": "3. Tệp không phải định dạng ảnh bị bỏ qua", "count": n_non_image, "note": "Đuôi không hợp lệ"},
        {"step": "4. Tổng tệp ảnh ứng viên kiểm tra", "count": len(df_valid) + n_corrupt, "note": "Từ data/train, valid, test gốc"},
        {"step": "5. Ảnh lỗi/hỏng bị loại (PIL verify + load)", "count": n_corrupt, "note": "Không đọc được hoặc bị cắt cụt"},
        {"step": "6. Ảnh đọc hợp lệ trước khi khử trùng", "count": dedup_stats["valid_before_dedup"], "note": "Đã tính xong MD5 & dHash"},
        {"step": "7. Ảnh trùng MD5 mâu thuẫn nhãn bị loại", "count": dedup_stats["conflict_files_removed"], "note": f"Thuộc {dedup_stats['conflict_md5_groups']} nhóm MD5 mâu thuẫn"},
        {"step": "8. Ảnh trùng MD5 cùng nhãn bị loại (tổng)", "count": dedup_stats["same_label_dup_removed"], "note": f"Nội split: {dedup_stats['within_split_dup_removed']} | Xuyên split gốc: {dedup_stats['cross_split_dup_removed']}"},
        {"step": "9. Tổng số ảnh sạch duy nhất giữ lại", "count": dedup_stats["clean_unique_images"], "note": f"Chia bằng {split_method_used}"},
    ]
    df_cleaning_summary = pd.DataFrame(cleaning_rows)
    df_cleaning_summary.to_csv(CLEANING_SUMMARY_CSV, index=False, encoding="utf-8")
    df_orig_vs_new.to_csv(ORIGINAL_VS_NEW_SPLIT_CSV, index=False, encoding="utf-8")
    df_split_summary.to_csv(SPLIT_SUMMARY_CSV, index=False, encoding="utf-8")

    raw_mb = round(float(df_valid["file_size"].sum()) / (1024 * 1024), 2)
    resized_mb = round(float(total_resized_bytes) / (1024 * 1024), 2)
    size_reduction_pct = round(100.0 * (1.0 - resized_mb / raw_mb), 2) if raw_mb > 0 else 0.0

    stage1_report = {
        "random_seed": RANDOM_SEED,
        "image_size": list(IMAGE_SIZE),
        "num_classes": NUM_CLASSES,
        "split_method": split_method_used,
        "orig_leakage_audit": orig_leakage_audit,
        "cleaning": {
            "ignored_directories": n_ignored_dirs,
            "hidden_or_system_files": n_hidden_files,
            "non_image_files": n_non_image,
            "corrupt_images": n_corrupt,
            **dedup_stats,
        },
        "dhash_near_duplicate_audit": dhash_audit,
        "storage": {
            "raw_valid_images_mb": raw_mb,
            "resized_224_images_mb": resized_mb,
            "images_224_tar_mb": tar_mb,
            "size_reduction_pct": size_reduction_pct,
        },
        "original_vs_new_split": orig_vs_new_rows,
        "orig_image_modes": {str(k): int(v) for k, v in df_meta["orig_mode"].value_counts().items()},
        "imbalance_after_cleaning": {
            "max_class": str(max_row["label_name"]),
            "max_count": int(max_row["total"]),
            "min_class": str(min_row["label_name"]),
            "min_count": int(min_row["total"]),
            "imbalance_ratio": imbalance_ratio,
        },
        "integrity_checks": integrity_checks,
    }
    STAGE1_REPORT_JSON.write_text(json.dumps(stage1_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== BẢNG TÓM TẮT LÀM SẠCH DỮ LIỆU ===")
    print(df_cleaning_summary.to_string(index=False))
    print(f"\nDung lượng ảnh gốc hợp lệ : {raw_mb:.1f} MB -> Sau resize 224x224: {resized_mb:.1f} MB (giảm {size_reduction_pct}%)")
    print(f"Đã lưu: {METADATA_CSV}")
    print(f"Đã lưu: {LABEL_MAPPING_JSON}")
    print(f"Đã lưu: {STAGE1_REPORT_JSON}")
    print("HOÀN TẤT GIAI ĐOẠN 1 (ZERO DATA LEAKAGE: PASS)!")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GĐ 1: Làm sạch, MD5/dHash, Resize 224x224 & Chia tập 70/15/15.")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Số luồng đọc/resize song song (mặc định: min(8, cpu_count)).",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95, help="Chất lượng JPEG 224x224 (mặc định: 95).")
    parser.add_argument("--dhash-threshold", type=int, default=4, help="Ngưỡng Hamming dHash (mặc định: 4).")
    parser.add_argument(
        "--skip-tar",
        action="store_true",
        help="Bỏ qua đóng gói data_processed/images_224.tar (nhanh hơn khi chạy local thuần).",
    )
    return parser


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    run_stage1(
        workers=args.workers,
        jpeg_quality=args.jpeg_quality,
        dhash_threshold=args.dhash_threshold,
        skip_tar=args.skip_tar,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
