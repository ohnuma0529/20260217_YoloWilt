#!/usr/bin/env python3
"""
YoloWilt - 萎れ定量化
Usage:
  python wilt.py --config configs/wilt.yaml
"""
import argparse
from yolo_wilt.wilt.tracker import WiltQuantifier


def main():
    parser = argparse.ArgumentParser(description="YoloWilt Wilt Quantification")
    parser.add_argument("--config", type=str, default="configs/wilt.yaml",
                        help="Path to wilt config YAML")
    args = parser.parse_args()

    quantifier = WiltQuantifier(args.config)
    quantifier.run()


if __name__ == "__main__":
    main()
