"""
訓練ランナー

YAML コンフィグに従い Ultralytics YOLO API で Detection / Pose モデルを訓練する.
"""
from pathlib import Path
from ultralytics import YOLO


def run_training(cfg: dict):
    """コンフィグに従い YOLO モデルの訓練を実行する.

    Args:
        cfg: train_detect.yaml または train_pose.yaml の内容.

    Returns:
        Ultralytics の Results オブジェクト.
    """
    data_yaml = str(Path(cfg["data"]["output_dir"]) / "data.yaml")
    model = YOLO(cfg["model"]["weights"])

    t = cfg["training"]
    aug = cfg.get("augmentation", {})
    exp = cfg["experiment"]

    results = model.train(
        data=data_yaml,
        epochs=t["epochs"],
        imgsz=cfg["model"]["imgsz"],
        batch=t.get("batch", -1),
        patience=t.get("patience", 50),
        optimizer=t.get("optimizer", "AdamW"),
        lr0=t.get("lr0", 0.01),
        lrf=t.get("lrf", 0.01),
        weight_decay=t.get("weight_decay", 0.0005),
        warmup_epochs=t.get("warmup_epochs", 3),
        # Augmentation
        mosaic=aug.get("mosaic", 1.0),
        mixup=aug.get("mixup", 0.0),
        copy_paste=aug.get("copy_paste", 0.0),
        degrees=aug.get("degrees", 0.0),
        translate=aug.get("translate", 0.1),
        scale=aug.get("scale", 0.5),
        shear=aug.get("shear", 0.0),
        flipud=aug.get("flipud", 0.0),
        fliplr=aug.get("fliplr", 0.5),
        hsv_h=aug.get("hsv_h", 0.015),
        hsv_s=aug.get("hsv_s", 0.7),
        hsv_v=aug.get("hsv_v", 0.4),
        erasing=aug.get("erasing", 0.4),
        # Experiment
        project=exp.get("project", "runs"),
        name=exp.get("name", "exp"),
        exist_ok=True,
        device=exp.get("device", "0"),
        plots=True,
    )
    return results
