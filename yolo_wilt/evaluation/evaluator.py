"""
検証モジュール

Detection → Crop → Pose のフルパイプラインを画像単位で実行し，可視化画像を生成する.
"""
import csv
import cv2
import yaml
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm

from yolo_wilt.utils import crop_and_estimate_pose
from yolo_wilt.wilt.visualization import draw_keypoints, draw_bbox


class Evaluator:
    """検証パイプライン.

    CSV アノテーションに含まれる画像に対し，
    Detection → 1.3x Crop → Pose 推定を行い，可視化画像を出力する.
    """

    def __init__(self, config_path: str):
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        # モデル読み込み
        self.det_model = YOLO(self.cfg["detection"]["weights"])
        self.pose_model = YOLO(self.cfg["pose"]["weights"])

        # パラメータ
        self.det_conf = self.cfg["detection"]["conf_threshold"]
        self.det_imgsz = self.cfg["detection"]["imgsz"]
        self.pose_conf = self.cfg["pose"]["conf_threshold"]
        self.pose_imgsz = self.cfg["pose"]["imgsz"]
        self.crop_margin = self.cfg["pose"]["crop_margin"]

        self.vis_cfg = self.cfg.get("visualization", {})
        self.output_dir = Path(self.cfg["output"]["dir"])

    def run(self):
        """検証を実行する."""
        ann_csv = Path(self.cfg["input"]["annotation_csv"])
        images_dir = Path(self.cfg["input"]["images_dir"])
        save_images = self.cfg["output"].get("save_images", True)

        img_out = self.output_dir / "images"
        img_out.mkdir(parents=True, exist_ok=True)

        # CSV から画像ファイル一覧を取得
        image_set = set()
        with open(ann_csv, "r") as f:
            for row in csv.DictReader(f):
                image_set.add(row["filename"])

        print(f"検証対象: {len(image_set)} 画像")

        for fn in tqdm(sorted(image_set), desc="Evaluating"):
            # ファイル名からパスを構築 (例: 31_04_HDR_20250430-0700.jpg → 31/20250430/)
            parts = fn.split("_")
            d_no = parts[0]
            d_date = parts[-1].split("-")[0] if len(parts) >= 4 else ""
            img_path = images_dir / d_no / d_date / fn
            if not img_path.exists():
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue

            # Detection
            det_results = self.det_model.predict(
                source=img, conf=self.det_conf,
                imgsz=self.det_imgsz, verbose=False
            )

            viz = img.copy()
            for r in det_results:
                if r.boxes is None:
                    continue
                for i, box in enumerate(r.boxes.xyxy.cpu().numpy()):
                    draw_bbox(viz, box, self.vis_cfg, label=i)
                    kpts = crop_and_estimate_pose(
                        img, box, self.pose_model,
                        self.crop_margin, self.pose_imgsz, self.pose_conf
                    )
                    if kpts and kpts["base"][2] > 0.3 and kpts["tip"][2] > 0.3:
                        draw_keypoints(viz, kpts["base"], kpts["tip"], self.vis_cfg)

            if save_images:
                cv2.imwrite(str(img_out / fn), viz)

        print(f"検証結果保存先: {self.output_dir}")
