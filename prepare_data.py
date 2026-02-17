#!/usr/bin/env python3
"""
YoloWilt - データセット準備
Usage:
  python prepare_data.py --config configs/train_detect.yaml
  python prepare_data.py --config configs/train_pose.yaml
"""
import argparse
import yaml
from yolo_wilt.data.prepare import prepare_detect_dataset, prepare_pose_dataset


def main():
    parser = argparse.ArgumentParser(description="YoloWilt Dataset Preparation")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to train config YAML")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    task = cfg["task"]
    if task == "detect":
        prepare_detect_dataset(cfg)
    elif task == "pose":
        prepare_pose_dataset(cfg)
    else:
        raise ValueError(f"Unknown task: {task}")


if __name__ == "__main__":
    main()
