#!/usr/bin/env python
from feco4dstem.dcnn import infer_dcnn_from_config
from feco4dstem.utils import load_yaml


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate phase/tilt/rotation maps from reconstructed 4D-STEM data.")
    parser.add_argument("--config", required=True, help="Path to DCNN inference YAML config.")
    args = parser.parse_args()
    infer_dcnn_from_config(load_yaml(args.config))


if __name__ == "__main__":
    main()
