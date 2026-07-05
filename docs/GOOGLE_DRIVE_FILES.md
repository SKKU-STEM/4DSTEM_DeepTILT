# Google Drive data and model files

The repository itself contains source code, configuration files, documentation, and small metadata files only. The large microscopy data and pretrained model weights are distributed through Google Drive.

## File list

| File | Google Drive file ID | Local target path | Use |
|---|---|---|---|
| `FeCo_4DSTEM_uint8.dm4` | `1KciKq4SpSF82d4ToPeF_Glo2mCx6islK` | `data/raw_dm4/FeCo_4DSTEM_uint8.dm4` | Optional CAE reconstruction input |
| `CAE_reconstructed.dm4` | `1R6V1UDd9v64Ac0zG674_28p3l2QaW4V3` | `data/reconstructed_dm4/CAE_reconstructed.dm4` | Main DCNN inference input |
| `pretrained_DCNN.pt` | `17_mwm6P5A7-pK8GiOJkawSXJ4rtws1p4` | `models/pretrained_DCNN.pt` | Pretrained DCNN weights |

## Direct links

```text
CAE_reconstructed.dm4:
https://drive.google.com/file/d/1R6V1UDd9v64Ac0zG674_28p3l2QaW4V3/view?usp=drive_link

FeCo_4DSTEM_uint8.dm4:
https://drive.google.com/file/d/1KciKq4SpSF82d4ToPeF_Glo2mCx6islK/view?usp=drive_link

pretrained_DCNN.pt:
https://drive.google.com/file/d/17_mwm6P5A7-pK8GiOJkawSXJ4rtws1p4/view?usp=drive_link
```

## Automatic download

```bash
python scripts/download_external_files.py --config configs/external_files_google_drive.yaml
```

If Google Drive returns a permission error, check that each file is shared as **Anyone with the link can view**.

## Reproducible usage paths

The example config files expect these local paths:

```text
configs/cae_reconstruct_example.yaml
  data/raw_dm4/FeCo_4DSTEM_uint8.dm4

configs/dcnn_infer_example.yaml
  data/reconstructed_dm4/CAE_reconstructed.dm4
  models/pretrained_DCNN.pt
```

## Not included

The simulated DCNN training dataset is not distributed. `scripts/train_dcnn.py` is provided for method transparency and for users who prepare their own simulated NBED image library.
