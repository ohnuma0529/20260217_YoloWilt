"""
データセット準備モジュール

CSV アノテーション + 画像ディレクトリから YOLO 訓練用データセットを生成する.

Detection: CSV → BBox ラベル (.txt) + 画像 symlink
Pose:      CSV → 1.3x クロップ画像 (.jpg) + キーポイントラベル (.txt)
"""
import csv
import cv2
from pathlib import Path
from tqdm import tqdm
import multiprocessing as mp


def _resolve_image_path(filename: str, dataset_no: str, images_dir: Path) -> Path | None:
    """ファイル名から画像パスを解決する.

    パス構造: images_dir / dataset_no / date / filename
    例: images/31/20250430/31_04_HDR_20250430-0700.jpg
    """
    parts = filename.split("_")
    date_str = parts[-1].split("-")[0] if len(parts) >= 4 else ""
    direct = images_dir / dataset_no / date_str / filename
    if direct.exists():
        return direct
    # フォールバック: 再帰検索
    dataset_dir = images_dir / dataset_no
    if dataset_dir.exists():
        for path in dataset_dir.rglob(filename):
            return path
    return None


# ─────────────────────────────────────────────────
# Detection
# ─────────────────────────────────────────────────

def prepare_detect_dataset(cfg: dict) -> str:
    """Detection 用データセットを生成する.

    CSV の各行から BBox (正規化 xywh) を求め，YOLO 形式 .txt に変換.
    画像は symlink で配置する.

    Returns:
        生成した data.yaml のパス.
    """
    ann_dir = Path(cfg["data"]["annotation_dir"])
    images_dir = Path(cfg["data"]["images_dir"])
    output_dir = Path(cfg["data"]["output_dir"])
    val_csv = set(cfg["data"].get("val_csv", []))
    exclude_csv = set(cfg["data"].get("exclude_csv", []))

    for split in ["train", "val"]:
        (output_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    stats = {"train_images": 0, "train_labels": 0,
             "val_images": 0, "val_labels": 0}

    for csv_path in tqdm(sorted(ann_dir.glob("*.csv")), desc="Detection データ準備"):
        if csv_path.name in exclude_csv:
            continue
        split = "val" if csv_path.name in val_csv else "train"
        d_no = csv_path.stem.split("_")[0]

        # 1 CSV → 画像ごとにラベルをグループ化
        image_labels: dict[str, list[str]] = {}
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fn = row["filename"]
                xmin, ymin = float(row["bbox_xmin"]), float(row["bbox_ymin"])
                xmax, ymax = float(row["bbox_xmax"]), float(row["bbox_ymax"])
                cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
                bw, bh = xmax - xmin, ymax - ymin
                image_labels.setdefault(fn, []).append(
                    f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                )

        for fn, labels in image_labels.items():
            img_path = _resolve_image_path(fn, d_no, images_dir)
            if img_path is None:
                continue
            # 画像 symlink
            dest_img = output_dir / split / "images" / fn
            if not dest_img.exists():
                try:
                    dest_img.symlink_to(img_path.resolve())
                except OSError:
                    pass
            # ラベルファイル
            dest_lbl = output_dir / split / "labels" / (Path(fn).stem + ".txt")
            dest_lbl.write_text("\n".join(labels) + "\n")
            stats[f"{split}_images"] += 1
            stats[f"{split}_labels"] += len(labels)

    # data.yaml 生成
    data_yaml = output_dir / "data.yaml"
    data_yaml.write_text(
        f"path: {output_dir.resolve()}\n"
        f"train: train/images\nval: val/images\n"
        f"names:\n  0: leaf\n\n"
        f"# Train: {stats['train_images']} images, {stats['train_labels']} labels\n"
        f"# Val: {stats['val_images']} images, {stats['val_labels']} labels\n"
    )

    print(f"Detection dataset: {output_dir}")
    print(f"  Train: {stats['train_images']} images, {stats['train_labels']} labels")
    print(f"  Val:   {stats['val_images']} images, {stats['val_labels']} labels")
    return str(data_yaml)


# ─────────────────────────────────────────────────
# Pose (1.3x Crop)
# ─────────────────────────────────────────────────

def _process_pose_csv(args: tuple) -> int:
    """1 CSV 分のクロップ画像 + ラベルを生成するワーカー."""
    csv_path, split, images_dir, output_dir, crop_margin, target_size = args
    img_out = output_dir / split / "images"
    lbl_out = output_dir / split / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    d_no = csv_path.stem.split("_")[0]
    count = 0

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    fn, leaf_id = row["filename"], row["leaf_id"]
                    img_path = _resolve_image_path(fn, d_no, images_dir)
                    if img_path is None:
                        continue
                    img = cv2.imread(str(img_path))
                    if img is None:
                        continue
                    h, w = img.shape[:2]

                    # BBox → ピクセル座標
                    xmin = float(row["bbox_xmin"]) * w
                    ymin = float(row["bbox_ymin"]) * h
                    xmax = float(row["bbox_xmax"]) * w
                    ymax = float(row["bbox_ymax"]) * h
                    bw, bh = xmax - xmin, ymax - ymin
                    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2

                    # クロップ領域 (正方形)
                    crop_size = max(bw, bh) * crop_margin
                    x1 = int(cx - crop_size / 2)
                    y1 = int(cy - crop_size / 2)
                    x2 = int(cx + crop_size / 2)
                    y2 = int(cy + crop_size / 2)

                    # パディング (画像外領域は黒で埋める)
                    pad = [max(0, -y1), max(0, y2 - h),
                           max(0, -x1), max(0, x2 - w)]
                    crop = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                    if any(p > 0 for p in pad):
                        crop = cv2.copyMakeBorder(
                            crop, pad[0], pad[1], pad[2], pad[3],
                            cv2.BORDER_CONSTANT, value=[0, 0, 0]
                        )
                    final = cv2.resize(crop, (target_size, target_size))

                    # キーポイント座標変換 (元画像→クロップ正規化)
                    base_x = (float(row["base_x"]) * w - x1) / crop_size
                    base_y = (float(row["base_y"]) * h - y1) / crop_size
                    tip_x = (float(row["tip_x"]) * w - x1) / crop_size
                    tip_y = (float(row["tip_y"]) * h - y1) / crop_size

                    # YOLO-pose ラベル: class cx cy w h kx1 ky1 v1 kx2 ky2 v2
                    label = (f"0 0.500000 0.500000 {bw/crop_size:.6f} {bh/crop_size:.6f} "
                             f"{base_x:.6f} {base_y:.6f} 1 "
                             f"{tip_x:.6f} {tip_y:.6f} 1")

                    out_name = f"{d_no}_{Path(fn).stem}_leaf{leaf_id}"
                    cv2.imwrite(str(img_out / f"{out_name}.jpg"), final)
                    (lbl_out / f"{out_name}.txt").write_text(label + "\n")
                    count += 1
                except Exception:
                    continue
    except Exception as e:
        print(f"Error in {csv_path.name}: {e}")
    return count


def prepare_pose_dataset(cfg: dict) -> str:
    """Pose 用クロップデータセットを生成する.

    各 CSV 行の BBox を crop_margin 倍に拡大して正方形クロップし，
    target_size にリサイズした 1 画像 = 1 葉のデータセットを作る.

    Returns:
        生成した data.yaml のパス.
    """
    ann_dir = Path(cfg["data"]["annotation_dir"])
    images_dir = Path(cfg["data"]["images_dir"])
    output_dir = Path(cfg["data"]["output_dir"])
    val_csv = set(cfg["data"].get("val_csv", []))
    exclude_csv = set(cfg["data"].get("exclude_csv", []))
    crop_margin = cfg["data"].get("crop_margin", 1.3)
    target_size = cfg["data"].get("target_size", 256)

    tasks = []
    for csv_path in sorted(ann_dir.glob("*.csv")):
        if csv_path.name in exclude_csv:
            continue
        split = "val" if csv_path.name in val_csv else "train"
        tasks.append((csv_path, split, images_dir, output_dir, crop_margin, target_size))

    print(f"Pose データ準備: {len(tasks)} CSV, crop_margin={crop_margin}")
    n_workers = min(8, max(1, len(tasks)))
    with mp.Pool(processes=n_workers) as pool:
        counts = list(tqdm(pool.imap(_process_pose_csv, tasks),
                           total=len(tasks), desc="Pose データ準備"))

    total = sum(counts)

    # data.yaml 生成
    data_yaml = output_dir / "data.yaml"
    data_yaml.write_text(
        f"path: {output_dir.resolve()}\n"
        f"train: train/images\nval: val/images\n"
        f"kpt_shape: [2, 3]\nflip_idx: [0, 1]\n"
        f"names:\n  0: leaf\n"
    )

    print(f"Pose dataset: {output_dir} ({total} samples)")
    return str(data_yaml)
