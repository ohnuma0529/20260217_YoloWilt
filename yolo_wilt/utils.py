"""
幾何計算・クロップ・姿勢推定ユーティリティ

Evaluator と WiltQuantifier で共通のクロップ → Pose 推定 → 座標逆変換を提供する.
"""
import cv2
import numpy as np


def calculate_iou(box1: list, box2: list) -> float:
    """2つの BBox (x1, y1, x2, y2) の IoU を計算する.

    Args:
        box1: [x1, y1, x2, y2] 形式の BBox.
        box2: [x1, y1, x2, y2] 形式の BBox.

    Returns:
        IoU 値 (0.0 ~ 1.0).
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def crop_and_estimate_pose(img, bbox_xyxy, pose_model, crop_margin, pose_imgsz, pose_conf):
    """BBox の 1.3x 領域をクロップし，Pose 推定を行い，元画像座標系のキーポイントを返す.

    処理手順:
      1. BBox を crop_margin 倍に拡大した正方形領域を計算
      2. 画像範囲でクリップし，パディングなしでリサイズ
      3. Pose モデルで Base/Tip を推定
      4. 推定座標をクロップ→元画像座標系に逆変換

    Args:
        img: 元画像 (BGR, numpy array).
        bbox_xyxy: [x1, y1, x2, y2] 形式の BBox (ピクセル座標).
        pose_model: Ultralytics YOLO-pose モデル.
        crop_margin: BBox 拡大倍率 (例: 1.3).
        pose_imgsz: Pose モデル入力解像度 (例: 256).
        pose_conf: Pose 推定の信頼度閾値.

    Returns:
        dict {"base": (x, y, conf), "tip": (x, y, conf)} or None.
        座標は元画像のピクセル座標系.
    """
    h, w = img.shape[:2]
    x1b, y1b, x2b, y2b = bbox_xyxy
    bw, bh = x2b - x1b, y2b - y1b
    cx, cy = (x1b + x2b) / 2, (y1b + y2b) / 2
    crop_size = max(bw, bh) * crop_margin

    # クロップ領域 → 画像範囲でクリップ
    sx1 = max(0, int(cx - crop_size / 2))
    sy1 = max(0, int(cy - crop_size / 2))
    sx2 = min(w, int(cx + crop_size / 2))
    sy2 = min(h, int(cy + crop_size / 2))
    crop = img[sy1:sy2, sx1:sx2]

    if crop.size == 0:
        return None

    crop_resized = cv2.resize(crop, (pose_imgsz, pose_imgsz))

    # Pose 推定
    results = pose_model.predict(
        source=crop_resized, conf=pose_conf,
        imgsz=pose_imgsz, verbose=False
    )

    # 最も信頼度の高いキーポイントを選択し，元画像座標に逆変換
    best_kpts, best_conf = None, -1.0
    for r in results:
        if r.keypoints is None:
            continue
        kpts_data = r.keypoints.data.cpu().numpy()
        scale_x = (sx2 - sx1) / pose_imgsz
        scale_y = (sy2 - sy1) / pose_imgsz
        for kpts in kpts_data:
            avg_conf = (kpts[0][2] + kpts[1][2]) / 2
            if avg_conf > best_conf:
                best_conf = avg_conf
                best_kpts = {
                    "base": (kpts[0][0] * scale_x + sx1,
                             kpts[0][1] * scale_y + sy1,
                             float(kpts[0][2])),
                    "tip":  (kpts[1][0] * scale_x + sx1,
                             kpts[1][1] * scale_y + sy1,
                             float(kpts[1][2])),
                }
    return best_kpts
