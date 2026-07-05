# Data and model files

This repository is intended to release the source code for the DeepTILT 4D-STEM workflow. Large microscopy datasets and pretrained model weights are distributed through Google Drive rather than committed to GitHub.

## Required files for inference reproduction

```text
data/reconstructed_dm4/CAE_reconstructed.dm4
models/pretrained_DCNN.pt
```

With these files, users can run the DCNN inference step and generate phase/tilt/rotation maps.

## Optional file for CAE reconstruction

```text
data/raw_dm4/FeCo_4DSTEM_uint8.dm4
```

With this file, users can run the CAE reconstruction step before DCNN inference.

## Google Drive links

See [`docs/GOOGLE_DRIVE_FILES.md`](GOOGLE_DRIVE_FILES.md) or use:

```bash
python scripts/download_external_files.py --config configs/external_files_google_drive.yaml
```

## Not included

The simulated DCNN training dataset is not included. The training script remains available for users who prepare their own simulated NBED image library.
