#!/usr/bin/env python3
"""
YoloWilt - 検証
Usage:
  python eval.py --config configs/eval.yaml
"""
import argparse
from yolo_wilt.evaluation.evaluator import Evaluator


def main():
    parser = argparse.ArgumentParser(description="YoloWilt Evaluation")
    parser.add_argument("--config", type=str, default="configs/eval.yaml",
                        help="Path to eval config YAML")
    args = parser.parse_args()

    evaluator = Evaluator(args.config)
    evaluator.run()


if __name__ == "__main__":
    main()
