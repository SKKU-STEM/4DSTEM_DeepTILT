# Data files

This folder is the local target for externally distributed 4D-STEM data files.
The data files are distributed through Google Drive and are ignored by Git by default.

Recommended layout:

```text
data/
├── raw_dm4/
│   └── FeCo_4DSTEM_uint8.dm4
└── reconstructed_dm4/
    └── CAE_reconstructed.dm4
```

## Google Drive files

- `FeCo_4DSTEM_uint8.dm4`  
  https://drive.google.com/file/d/1KciKq4SpSF82d4ToPeF_Glo2mCx6islK/view?usp=drive_link

- `CAE_reconstructed.dm4`  
  https://drive.google.com/file/d/1R6V1UDd9v64Ac0zG674_28p3l2QaW4V3/view?usp=drive_link

## Download command

From the repository root:

```bash
python scripts/download_external_files.py --config configs/external_files_google_drive.yaml
```

The simulated DCNN training dataset is not included in this repository.
