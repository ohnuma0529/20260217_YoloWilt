#!/usr/bin/env python3
"""
YoloWilt - 訓練
Usage:
  python train.py --config configs/train_detect.yaml
  python train.py --config configs/train_pose.yaml
"""
import argparse
import yaml
from yolo_wilt.training.trainer import run_training


def main():
    parser = argparse.ArgumentParser(description="YoloWilt Training")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to train config YAML")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    print(f"Starting {cfg['task']} training...")
    run_training(cfg)


if __name__ == "__main__":
    main()
