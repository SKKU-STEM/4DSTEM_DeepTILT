# 4DSTEM_DeepTILT

Deep-learning-assisted 4D-STEM workflow for high-precision tilt orientation mapping of Fe-Co thin films.

## High-Precision Texture Analysis of Fe-Co Metal Thin Films via Deep-Learning Four-Dimensional Scanning Transmission Electron Microscopy

Young-Hoon Kim*, Sang-Hyeok Yang, Su Jae Kim, Su-Hyeon Nam, Jeong-Hyeon Jo, Se-Young Jeong, Ho-Sup Kim*, and Young-Min Kim*

Accepted in *npj Computational Materials* (2026)  
DOI: `10.1038/s41524-026-02190-y`

---

## Overview

This repository provides source code and example inference scripts for the DeepTILT workflow used for high-precision texture and tilt-orientation mapping of Fe-Co thin films from 4D-STEM datasets.

The workflow consists of two main steps:

1. **CAE-based 4D-STEM reconstruction**  
   A convolutional autoencoder (CAE) is used to denoise and reconstruct pixel-wise nano-beam electron diffraction (NBED) patterns from 4D-STEM datasets.

2. **DCNN-based tilt orientation mapping**  
   A deep convolutional neural network (DCNN) predicts local phase/symmetry class, x-tilt, y-tilt, and in-plane rotation from reconstructed diffraction patterns.

This public repository is organized for **code release and inference reproduction**. The simulated DCNN training dataset is **not distributed** in this repository. Users can reproduce the mapping workflow using the provided Google Drive data/model files.

---

## Repository structure

```text
4DSTEM_DeepTILT/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── .gitattributes
│
├── configs/
│   ├── external_files_google_drive.yaml  # Google Drive file IDs and local target paths
│   ├── cae_reconstruct_example.yaml      # CAE reconstruction config
│   ├── dcnn_infer_example.yaml           # DCNN inference config using pretrained weights
│   └── dcnn_train_example.yaml           # Optional DCNN training config; training dataset not included
│
├── scripts/
│   ├── download_external_files.py        # Download Google Drive data/model files
│   ├── run_cae_reconstruct.py            # Train CAE on uint8 4D-STEM dm4 and export reconstruction
│   ├── infer_dcnn_maps.py                # Generate phase/tilt/rotation maps from reconstructed dm4
│   └── train_dcnn.py                     # Optional retraining script for an external simulated dataset
│
├── src/
│   └── feco4dstem/
│       ├── cae.py                        # CAE architecture and reconstruction utilities
│       ├── dcnn.py                       # DCNN architecture, training, and inference utilities
│       ├── io.py                         # DigitalMicrograph/HyperSpy I/O helpers
│       └── utils.py                      # Shared utility functions
│
├── data/
│   └── README.md                         # Local target folder for downloaded dm4 files
│
├── models/
│   └── README.md                         # Local target folder for downloaded pretrained weights
│
├── results/
│   └── .gitkeep
│
├── docs/
│   ├── DATA_AND_MODEL_FILES.md
│   └── GOOGLE_DRIVE_FILES.md
│
└── legacy/
    ├── CAE_original.py                   # Original CAE script before cleanup
    └── train_multiple2_original.py       # Original DCNN script before cleanup
```

---

## Data and pretrained model files

The following files are distributed through Google Drive and are not committed to GitHub as normal Git files.

| File | Purpose | Local path |
|---|---|---|
| `FeCo_4DSTEM_uint8.dm4` | Raw/aligned 4D-STEM dataset converted to uint8. Used for optional CAE reconstruction. | `data/raw_dm4/FeCo_4DSTEM_uint8.dm4` |
| `CAE_reconstructed.dm4` | CAE-reconstructed 4D-STEM dataset. Used as the main input for DCNN inference. | `data/reconstructed_dm4/CAE_reconstructed.dm4` |
| `pretrained_DCNN.pt` | Pretrained DCNN model weights. | `models/pretrained_DCNN.pt` |

Google Drive links:

```text
CAE_reconstructed.dm4:
https://drive.google.com/file/d/1R6V1UDd9v64Ac0zG674_28p3l2QaW4V3/view?usp=drive_link

FeCo_4DSTEM_uint8.dm4:
https://drive.google.com/file/d/1KciKq4SpSF82d4ToPeF_Glo2mCx6islK/view?usp=drive_link

pretrained_DCNN.pt:
https://drive.google.com/file/d/17_mwm6P5A7-pK8GiOJkawSXJ4rtws1p4/view?usp=drive_link
```

Make sure the Google Drive sharing setting is set to **Anyone with the link can view**.

### Automatic download

```bash
python scripts/download_external_files.py --config configs/external_files_google_drive.yaml
```

This command downloads the files to the local paths expected by the example configs.

### Manual placement

If automatic download does not work, download the files manually and place them as follows:

```text
data/
├── raw_dm4/
│   └── FeCo_4DSTEM_uint8.dm4
└── reconstructed_dm4/
    └── CAE_reconstructed.dm4

models/
└── pretrained_DCNN.pt
```

The simulated DCNN training dataset is **not included**. The training code is provided for method transparency and for users who prepare their own simulated NBED library.

---

## Installation

```bash
conda create -n deeptilt python=3.10 -y
conda activate deeptilt

pip install -r requirements.txt
pip install -e .
```

For GPU acceleration, install the PyTorch build that matches your CUDA version before installing the remaining packages.

---

## Quick start: reproduce DCNN tilt-map inference

After downloading `CAE_reconstructed.dm4` and `pretrained_DCNN.pt`, run:

```bash
python scripts/infer_dcnn_maps.py --config configs/dcnn_infer_example.yaml
```

Main outputs:

```text
results/dcnn_maps/FeCo_4DSTEM/
├── phase_index.npy
├── x_tilt_mrad.npy
├── y_tilt_mrad.npy
├── rotation_deg.npy
├── phase_rgb.tif
├── x_tilt_rgb.tif
├── y_tilt_rgb.tif
└── rotation_rgb.tif
```

---

## Optional: CAE reconstruction from uint8 4D-STEM dm4

If you want to regenerate the CAE-reconstructed dataset from `FeCo_4DSTEM_uint8.dm4`, edit:

```bash
configs/cae_reconstruct_example.yaml
```

Then run:

```bash
python scripts/run_cae_reconstruct.py --config configs/cae_reconstruct_example.yaml
```

Main outputs:

```text
results/cae/FeCo_4DSTEM/
├── train_loss.csv
├── cae_model.pt
├── reconstructed_sig.npy
├── reconstructed_sig.hspy
└── reconstructed_sig.blo        # optional, depending on HyperSpy/RosettaSciIO support
```

---

## Optional: DCNN retraining

The training script is included, but the simulated training dataset is not included in this repository.

Expected dataset format:

```text
external_train_dataset/
├── Fe/
│   ├── -150_-150_*.png
│   ├── -150_-145_*.png
│   └── ...
├── MgO/
│   └── ...
└── Zero/
    └── ...
```

The filename parser expects the first two underscore-separated tokens to indicate x-tilt and y-tilt values in mrad. For example:

```text
Fe/-005_010_thicknessXX_rotationYY.png
```

After preparing an external training dataset, edit:

```bash
configs/dcnn_train_example.yaml
```

Then run:

```bash
python scripts/train_dcnn.py --config configs/dcnn_train_example.yaml
```

---

## Notes on large files

`.dm4`, `.pt`, `.npy`, `.blo`, and `.hspy` files are ignored by default in `.gitignore` to avoid accidentally committing large data/model files. The recommended public repository structure is:

- GitHub repository: source code, configs, documentation, and download script
- Google Drive: example 4D-STEM data and pretrained model files
- Optional long-term archival: Zenodo, Figshare, institutional repository, or GitHub Release

---

## Citation

If you use this code, please cite:

```bibtex
@article{KimYang2026DeepTILT,
  title   = {High-Precision Texture Analysis of Fe-Co Metal Thin Films via Deep-Learning Four-Dimensional Scanning Transmission Electron Microscopy},
  author  = {Kim, Young-Hoon and Yang, Sang-Hyeok and Kim, Su Jae and Nam, Su-Hyeon and Jo, Jeong-Hyeon and Jeong, Se-Young and Kim, Ho-Sup and Kim, Young-Min},
  journal = {npj Computational Materials},
  year    = {2026},
  doi     = {10.1038/s41524-026-02190-y}
}
```

---

## License

This code is released under the MIT License. See `LICENSE` for details.
