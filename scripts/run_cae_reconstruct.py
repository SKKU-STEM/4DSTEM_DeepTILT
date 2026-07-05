#!/usr/bin/env python
from feco4dstem.cae import run_cae_from_config
from feco4dstem.utils import load_yaml


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train CAE and reconstruct 4D-STEM data.")
    parser.add_argument("--config", required=True, help="Path to CAE YAML config.")
    args = parser.parse_args()
    run_cae_from_config(load_yaml(args.config))


if __name__ == "__main__":
    main()
