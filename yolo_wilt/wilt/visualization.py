"""
可視化ユーティリティ

BBox・キーポイントの描画と動画生成機能を提供する.
"""
import cv2
from pathlib import Path


def draw_keypoints(img, base, tip, vis_cfg, label=None):
    """Base/Tip キーポイントとラインを描画する.

    Args:
        img: 描画先画像 (BGR).
        base: (x, y, conf) の Base キーポイント.
        tip: (x, y, conf) の Tip キーポイント.
        vis_cfg: 可視化設定 dict.
        label: ラベル文字列 (省略可).
    """
    base_color = tuple(vis_cfg.get("base_color", [0, 0, 255]))
    tip_color = tuple(vis_cfg.get("tip_color", [255, 0, 0]))
    line_color = tuple(vis_cfg.get("line_color", [0, 255, 0]))
    radius = vis_cfg.get("point_radius", 4)
    thickness = vis_cfg.get("line_thickness", 2)

    pt_base = (int(base[0]), int(base[1]))
    pt_tip = (int(tip[0]), int(tip[1]))

    cv2.line(img, pt_base, pt_tip, line_color, thickness)
    cv2.circle(img, pt_base, radius, base_color, -1)
    cv2.circle(img, pt_tip, radius, tip_color, -1)

    if label is not None:
        cv2.putText(img, str(label), (pt_base[0] + 5, pt_base[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, base_color, 1)
    return img


def draw_bbox(img, bbox_xyxy, vis_cfg, label=None):
    """BBox (x1, y1, x2, y2) を描画する.

    Args:
        img: 描画先画像 (BGR).
        bbox_xyxy: [x1, y1, x2, y2] のリスト.
        vis_cfg: 可視化設定 dict.
        label: ラベル文字列 (省略可).
    """
    color = tuple(vis_cfg.get("bbox_color", [0, 0, 255]))
    thickness = vis_cfg.get("line_thickness", 2)
    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if label is not None:
        cv2.putText(img, str(label), (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return img


def create_video(image_dir, output_path, fps=10):
    """画像群から MP4 動画を生成する.

    Args:
        image_dir: 画像ディレクトリのパス.
        output_path: 出力動画ファイルのパス.
        fps: フレームレート (default: 10).
    """
    images = sorted(Path(image_dir).glob("*.jpg"))
    if not images:
        print(f"  動画生成スキップ: {image_dir} に画像なし")
        return

    frame = cv2.imread(str(images[0]))
    h, w = frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is not None:
            writer.write(frame)

    writer.release()
    print(f"  動画保存: {output_path}")
