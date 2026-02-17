# YoloWilt

YOLO ベースの葉検出 (Detection)・姿勢推定 (Pose)・萎れ定量化パイプライン.

## 概要

トマト等の葉を対象に，以下の 3 つの機能を提供する.

| 機能 | 説明 | モデル |
|------|------|--------|
| **Detection** | 画像中の全ての葉を BBox で検出 | YOLOv11n |
| **Pose** | 1 枚の葉から Base（基部）・Tip（先端）のキーポイントを推定 | YOLOv11n-pose |
| **Wilt** | 時系列画像で葉を追跡し，萎れの可視化・定量化を行う | Detection + Pose |

## ディレクトリ構造

```
YoloWilt/
├── prepare_data.py           # データセット準備
├── train.py                  # 訓練
├── eval.py                   # 検証（Detection → Crop → Pose）
├── wilt.py                   # 萎れ定量化
├── configs/
│   ├── train_detect.yaml     # Detection 訓練設定
│   ├── train_pose.yaml       # Pose 訓練設定
│   ├── eval.yaml             # 検証設定
│   └── wilt.yaml             # 萎れ定量化設定
├── weights/
│   ├── yolo11n.pt            # YOLOv11n 事前学習済み重み（Detection 新規訓練用）
│   ├── yolo11n-pose.pt       # YOLOv11n-pose 事前学習済み重み（Pose 新規訓練用）
│   ├── detect_best.pt        # Detection 訓練済みモデル
│   └── pose_best.pt          # Pose 訓練済みモデル
├── yolo_wilt/                # コアパッケージ
│   ├── utils.py              # 共通ユーティリティ（IoU, クロップ→Pose推定）
│   ├── data/
│   │   └── prepare.py        # Detection/Pose データセット生成
│   ├── training/
│   │   └── trainer.py        # YOLO 訓練ラッパー
│   ├── evaluation/
│   │   └── evaluator.py      # Detection→Crop→Pose 検証パイプライン
│   └── wilt/
│       ├── tracker.py        # 萎れ定量化パイプライン
│       └── visualization.py  # BBox・キーポイント描画ユーティリティ
├── runs/                     # 訓練結果（自動生成）
├── results/                  # 検証・萎れ定量化結果（自動生成）
├── requirements.txt
└── .gitignore
```

## 環境構築

### 前提条件

- Python 3.11+
- CUDA 対応 GPU（NVIDIA GeForce RTX 3090 で動作確認済み）

### セットアップ

```bash
git clone <repository_url>
cd YoloWilt
pip install -r requirements.txt
```

`requirements.txt`:
```
ultralytics>=8.0.0
opencv-python>=4.5.0
numpy
tqdm
pyyaml
```

## 使い方

全てのスクリプトは `--config` で YAML 設定ファイルを指定して実行する.

### 1. データセット準備

CSV アノテーション + 画像ディレクトリから YOLO 訓練用データセットを生成する.

```bash
# Detection 用データセット
python prepare_data.py --config configs/train_detect.yaml

# Pose 用データセット（1.3x クロップ画像生成）
python prepare_data.py --config configs/train_pose.yaml
```

#### 入力データ形式

CSV アノテーションファイル（`{area}_{date}.csv`）:

| 列名 | 説明 |
|------|------|
| `filename` | 画像ファイル名 |
| `leaf_id` | 葉の ID |
| `bbox_xmin`, `bbox_ymin`, `bbox_xmax`, `bbox_ymax` | BBox 正規化座標 (0-1) |
| `base_x`, `base_y` | Base キーポイント正規化座標（Pose のみ） |
| `tip_x`, `tip_y` | Tip キーポイント正規化座標（Pose のみ） |

画像ディレクトリ構造:
```
images/
├── 31/
│   ├── 20250430/
│   │   ├── 31_04_HDR_20250430-0700.jpg
│   │   └── ...
│   └── 20250514/
└── 34/
    └── ...
```

### 2. 訓練

```bash
# Detection 訓練
python train.py --config configs/train_detect.yaml

# Pose 訓練
python train.py --config configs/train_pose.yaml
```

訓練結果は `runs/{experiment_name}/` に保存される.
訓練済み重みを更新する場合は `weights/` にコピーする:

```bash
cp runs/leaf_detection/weights/best.pt weights/detect_best.pt
cp runs/leaf_pose/weights/best.pt weights/pose_best.pt
```

### 3. 検証

Detection → Crop → Pose の全パイプラインを画像単位で実行し，可視化画像を出力する.

```bash
python eval.py --config configs/eval.yaml
```

### 4. 萎れ定量化

時系列画像から葉を追跡し，キーポイントを推定する.

```bash
python wilt.py --config configs/wilt.yaml
```

#### 萎れ定量化パイプライン

```
最初のフレーム:
  YOLOv11 Detect で全葉を検出
  → 面積 × 中央度のスコアで上位 top_n 個を追跡対象に選定

以降のフレーム:
  YOLOv11 Detect で全葉を検出
  → 各追跡対象について，前回 BBox との IoU を計算
    ├─ max IoU ≥ 閾値 → 検出 BBox で更新
    └─ max IoU < 閾値 → 前回 BBox をそのまま維持

全フレーム（共通）:
  BBox × 1.3 をクロップ → 256×256 にリサイズ
  → YOLOv11-pose で Base/Tip を推定
  → 推定座標を元画像座標系に逆変換
```

#### 出力

出力は**日付フォルダごと**に整理される.
どの出力を生成するかは `configs/wilt.yaml` の `output` セクションで制御する.

```yaml
output:
  dir: results/wilt
  save_images: true    # 可視化画像
  save_video: true     # 可視化動画
  save_csv: true       # トラッキング CSV
```

出力構造:
```
results/wilt/
└── 20251114/
    ├── images/           # 可視化画像
    ├── video.mp4         # 可視化動画
    └── tracking.csv      # トラッキング CSV
```

#### tracking.csv 形式

正規化座標 (0-1) で記録.

| 列 | 説明 |
|----|------|
| `frame` | 画像ファイル名 |
| `leaf_id` | 葉 ID |
| `cx`, `cy` | BBox 中心座標 |
| `w`, `h` | BBox 幅・高さ |
| `base_x`, `base_y` | 葉の基部 (Base) 座標 |
| `tip_x`, `tip_y` | 葉の先端 (Tip) 座標 |

## コンフィグファイル

### `configs/train_detect.yaml` — Detection 訓練

| セクション | 主な項目 | 説明 |
|-----------|---------|------|
| `data` | `annotation_dir`, `images_dir`, `val_csv`, `exclude_csv` | アノテーションと画像のパス |
| `model` | `weights`, `imgsz` | ベースモデルと入力解像度 |
| `training` | `epochs`, `batch`, `optimizer`, `lr0`, `patience` | 学習ハイパーパラメータ |
| `augmentation` | `mosaic`, `fliplr`, `hsv_*`, `degrees` | データ拡張設定 |
| `experiment` | `project`, `name`, `device` | 実験名と GPU 指定 |

### `configs/train_pose.yaml` — Pose 訓練

Detection と同様の構成に加え:

| 項目 | デフォルト | 説明 |
|-----|-----------|------|
| `data.crop_margin` | 1.3 | BBox をこの倍率で拡大しクロップ |
| `data.target_size` | 256 | クロップ後のリサイズ解像度 |

### `configs/wilt.yaml` — 萎れ定量化

| セクション | 主な項目 | 説明 |
|-----------|---------|------|
| `detection` | `weights`, `conf_threshold`, `top_n` | 検出モデルと追跡数 |
| `tracking` | `iou_threshold` | IoU ベース追跡の閾値 |
| `pose` | `weights`, `crop_margin`, `imgsz` | 姿勢推定モデル設定 |
| `input` | `image_dir`, `time_range` | 入力画像と時間帯 |
| `output` | `save_images`, `save_video`, `save_csv` | 出力制御 |
| `visualization` | `base_color`, `tip_color`, `line_color` | 描画色 (BGR) |
