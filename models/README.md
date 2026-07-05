# Model weights

This folder is the local target for externally distributed pretrained DCNN weights.
Model files are distributed through Google Drive and are ignored by Git by default.

Recommended layout:

```text
models/
└── pretrained_DCNN.pt
```

## Google Drive file

- `pretrained_DCNN.pt`  
  https://drive.google.com/file/d/17_mwm6P5A7-pK8GiOJkawSXJ4rtws1p4/view?usp=drive_link

## Download command

From the repository root:

```bash
python scripts/download_external_files.py --config configs/external_files_google_drive.yaml
```
