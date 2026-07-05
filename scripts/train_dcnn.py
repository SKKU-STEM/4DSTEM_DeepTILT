#!/usr/bin/env python
from feco4dstem.dcnn import train_dcnn_from_config
from feco4dstem.utils import load_yaml


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train DCNN for phase/tilt/rotation classification.")
    parser.add_argument("--config", required=True, help="Path to DCNN training YAML config.")
    args = parser.parse_args()
    train_dcnn_from_config(load_yaml(args.config))


if __name__ == "__main__":
    main()
