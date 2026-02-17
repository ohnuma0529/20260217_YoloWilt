"""
萎れ定量化パイプライン

処理フロー:
  1. 初期フレーム: YOLOv11 Detect で全葉を検出し，面積×中央度スコアで top_n 個を選定
  2. 後続フレーム: 前回 BBox との IoU で追跡を更新（IoU < 閾値なら前回 BBox を維持）
  3. 全フレーム共通: BBox の crop_margin 倍をクロップ → Pose 推定 → 元画像座標に逆変換

出力（日付フォルダごと）:
  - images/     : 可視化画像
  - tracking.csv: YOLO 形式正規化座標 (0-1)
  - video.mp4   : 可視化動画
"""
import re
import csv
import cv2
import numpy as np
import yaml
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm

from yolo_wilt.utils import calculate_iou, crop_and_estimate_pose
from yolo_wilt.wilt.visualization import draw_keypoints, draw_bbox, create_video

# CSV 出力の列名
CSV_FIELDS = ["frame", "leaf_id", "cx", "cy", "w", "h",
              "base_x", "base_y", "tip_x", "tip_y"]


class WiltQuantifier:
    """萎れ定量化パイプライン."""

    def __init__(self, config_path: str):
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        # モデル
        self.det_model = YOLO(self.cfg["detection"]["weights"])
        self.pose_model = YOLO(self.cfg["pose"]["weights"])

        # Detection パラメータ
        det_cfg = self.cfg["detection"]
        self.det_conf = det_cfg["conf_threshold"]
        self.det_imgsz = det_cfg["imgsz"]
        self.top_n = det_cfg.get("top_n", 5)
        self.center_weight = det_cfg.get("center_weight", 0.5)
        self.area_weight = det_cfg.get("area_weight", 0.5)

        # Tracking パラメータ
        self.iou_threshold = self.cfg["tracking"]["iou_threshold"]

        # Pose パラメータ
        pose_cfg = self.cfg["pose"]
        self.pose_conf = pose_cfg["conf_threshold"]
        self.pose_imgsz = pose_cfg["imgsz"]
        self.crop_margin = pose_cfg["crop_margin"]

        # 出力設定
        self.vis_cfg = self.cfg.get("visualization", {})
        self.output_cfg = self.cfg["output"]

    # ── ヘルパーメソッド ──────────────────────────

    @staticmethod
    def _extract_time(filename: str) -> str | None:
        """ファイル名から HH:MM 形式の時刻を抽出する.

        例: '34_04_HDR_20251114-0700.jpg' → '07:00'
        """
        match = re.search(r"-(\d{4})\.", filename)
        if match:
            t = match.group(1)
            return f"{t[:2]}:{t[2:]}"
        return None

    def _filter_by_time(self, img_dir: str) -> list[Path]:
        """time_range でフィルタした画像パスリストを返す."""
        img_paths = sorted(Path(img_dir).glob("*.jpg"))
        time_range = self.cfg["input"].get("time_range")
        if not time_range:
            return img_paths

        start, end = time_range
        return [p for p in img_paths
                if (t := self._extract_time(p.name)) and start <= t <= end]

    def _detect_all(self, img) -> list[list[float]]:
        """全葉を検出し BBox リスト [[x1,y1,x2,y2], ...] を返す."""
        results = self.det_model.predict(
            source=img, conf=self.det_conf,
            imgsz=self.det_imgsz, verbose=False
        )
        boxes = []
        for r in results:
            if r.boxes is not None:
                boxes.extend(r.boxes.xyxy.cpu().numpy().tolist())
        return boxes

    def _select_targets(self, boxes: list, img_shape: tuple) -> list:
        """面積 × 中央度のスコアで追跡対象を top_n 個選定する.

        Args:
            boxes: BBox リスト [[x1,y1,x2,y2], ...].
            img_shape: 画像の (H, W, C).

        Returns:
            選定された BBox のリスト.
        """
        h, w = img_shape[:2]
        cx_img, cy_img = w / 2, h / 2
        max_dist = np.sqrt(cx_img ** 2 + cy_img ** 2)

        scored = []
        for box in boxes:
            area = (box[2] - box[0]) * (box[3] - box[1])
            bcx = (box[0] + box[2]) / 2
            bcy = (box[1] + box[3]) / 2
            dist = np.sqrt((bcx - cx_img) ** 2 + (bcy - cy_img) ** 2)
            center_score = 1.0 - dist / max_dist
            area_score = area / (w * h)
            score = self.center_weight * center_score + self.area_weight * area_score
            scored.append((score, box))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [s[1] for s in scored[:self.top_n]]

    def _update_tracking(self, prev_boxes: list, det_boxes: list) -> list:
        """IoU ベースで各追跡対象の BBox を更新する.

        max IoU >= threshold → 検出 BBox で更新.
        max IoU <  threshold → 前回 BBox を維持.
        """
        updated = []
        for prev in prev_boxes:
            best_iou, best_box = 0.0, None
            for det in det_boxes:
                iou = calculate_iou(prev, det)
                if iou > best_iou:
                    best_iou = iou
                    best_box = det
            updated.append(best_box if best_iou >= self.iou_threshold else prev)
        return updated

    # ── メイン処理 ────────────────────────────

    def _process_date(self, img_dir: str, date_name: str, output_root: Path):
        """1日分のデータを処理する."""
        images = self._filter_by_time(img_dir)
        if not images:
            print(f"  {date_name}: 画像なし → スキップ")
            return

        # 出力ディレクトリ
        date_dir = output_root / date_name
        img_out = date_dir / "images"
        img_out.mkdir(parents=True, exist_ok=True)

        save_images = self.output_cfg.get("save_images", True)
        save_video = self.output_cfg.get("save_video", True)
        save_csv = self.output_cfg.get("save_csv", True)

        tracked_boxes = None
        csv_rows = []

        for frame_idx, img_path in enumerate(tqdm(images, desc=f"  {date_name}")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            # ── 検出 & 追跡 ──
            det_boxes = self._detect_all(img)
            if frame_idx == 0:
                tracked_boxes = self._select_targets(det_boxes, img.shape)
                print(f"  追跡対象: {len(tracked_boxes)} 葉")
            else:
                tracked_boxes = self._update_tracking(tracked_boxes, det_boxes)

            # ── Pose 推定 & 可視化 & CSV ──
            viz = img.copy()
            for leaf_id, box in enumerate(tracked_boxes):
                kpts = crop_and_estimate_pose(
                    img, box, self.pose_model,
                    self.crop_margin, self.pose_imgsz, self.pose_conf
                )

                draw_bbox(viz, box, self.vis_cfg, label=leaf_id)
                if kpts and kpts["base"][2] > 0.3 and kpts["tip"][2] > 0.3:
                    draw_keypoints(viz, kpts["base"], kpts["tip"],
                                   self.vis_cfg, label=leaf_id)

                # CSV 行の作成 (正規化座標)
                csv_rows.append({
                    "frame": img_path.name,
                    "leaf_id": leaf_id,
                    "cx": f"{((box[0] + box[2]) / 2) / w:.6f}",
                    "cy": f"{((box[1] + box[3]) / 2) / h:.6f}",
                    "w": f"{(box[2] - box[0]) / w:.6f}",
                    "h": f"{(box[3] - box[1]) / h:.6f}",
                    "base_x": f"{kpts['base'][0] / w:.6f}" if kpts else "0",
                    "base_y": f"{kpts['base'][1] / h:.6f}" if kpts else "0",
                    "tip_x": f"{kpts['tip'][0] / w:.6f}" if kpts else "0",
                    "tip_y": f"{kpts['tip'][1] / h:.6f}" if kpts else "0",
                })

            if save_images:
                cv2.imwrite(str(img_out / img_path.name), viz)

        # CSV 保存
        if save_csv and csv_rows:
            csv_path = date_dir / "tracking.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerows(csv_rows)
            print(f"  CSV 保存: {csv_path}")

        # 動画保存
        if save_video and save_images:
            create_video(str(img_out), str(date_dir / "video.mp4"))

    def run(self):
        """萎れ定量化を実行する.

        image_dir の構造を自動判定:
          - JPEG が直下にある → 単一日付として処理
          - サブフォルダがある → 各サブフォルダを日付として処理
        """
        img_dir = Path(self.cfg["input"]["image_dir"])
        output_root = Path(self.output_cfg["dir"])
        output_root.mkdir(parents=True, exist_ok=True)

        if any(img_dir.glob("*.jpg")):
            print(f"処理開始: {img_dir.name}")
            self._process_date(str(img_dir), img_dir.name, output_root)
        else:
            sub_dirs = sorted(d for d in img_dir.iterdir() if d.is_dir())
            if sub_dirs:
                for sub in sub_dirs:
                    print(f"処理開始: {sub.name}")
                    self._process_date(str(sub), sub.name, output_root)
            else:
                print(f"画像が見つかりません: {img_dir}")
