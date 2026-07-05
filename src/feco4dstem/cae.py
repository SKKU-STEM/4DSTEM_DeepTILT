from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import hyperspy.api as hs
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .io import load_dm4_data, save_signal_stack
from .utils import ensure_dir, get_device, normalize_standard, set_seed


class ConvolutionalAutoEncoder(nn.Module):
    """Convolutional autoencoder for 4D-STEM NBED/CBED reconstruction.

    The architecture follows the paper setting: three convolutional encoder
    blocks, a linear latent manifold, and three transposed-convolution decoder
    blocks. For `input_size=192` and `latent_dim=64`, the encoder channel
    sequence is 64 -> 32 -> 16 and the decoder sequence is 16 -> 32 -> 64 -> 1.
    """

    def __init__(self, input_size: int = 192, latent_dim: int = 64):
        super().__init__()
        if input_size % 8 != 0:
            raise ValueError("input_size must be divisible by 8 because the encoder downsamples three times.")
        if latent_dim % 4 != 0:
            raise ValueError("latent_dim must be divisible by 4.")

        self.input_size = input_size
        self.latent_dim = latent_dim
        c1 = latent_dim
        c2 = latent_dim // 2
        c3 = latent_dim // 4
        feature_size = input_size // 8
        flat_dim = c3 * feature_size * feature_size

        self.encoder = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=5, stride=2, padding=2, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, kernel_size=5, stride=2, padding=2, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c3, kernel_size=5, stride=2, padding=2, bias=False),
            nn.ReLU(inplace=True),
        )
        self.manifold = nn.Sequential(
            nn.Linear(flat_dim, latent_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(latent_dim, flat_dim, bias=False),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c3, c2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c2, c1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c1, 1, kernel_size=4, stride=2, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        n, c, h, w = z.shape
        z = z.reshape(n, c * h * w)
        z = self.manifold(z)
        z = z.reshape(n, c, h, w)
        return self.decoder(z)


@dataclass
class CAEPreprocessConfig:
    rebin_cbed_size: int = 192
    auto_crop: bool = True
    threshold_for_center: float = 200.0
    collection_angle_mrad: float = 96.0
    zero_disk_radius_mrad: float = 15.0
    eps: float = 1e-8


def _auto_crop_4dstem(data: np.ndarray, config: CAEPreprocessConfig) -> np.ndarray:
    """Crop diffraction patterns around the transmitted disk estimated from the mean pattern."""
    mean_pattern = data.mean(axis=(0, 1)).astype(np.float32)
    mn, mx = mean_pattern.min(), mean_pattern.max()
    if mx <= mn:
        return data
    mean_uint8 = (mean_pattern - mn) * 255.0 / (mx - mn)

    mask = mean_uint8 > config.threshold_for_center
    if mask.sum() == 0:
        return data

    center_yx = np.round(np.argwhere(mask).mean(axis=0)).astype(int)
    radius_px = int(round(np.sqrt(mask.sum() / np.pi)))
    crop_size = int(round((radius_px * 2 + 1) * config.collection_angle_mrad / config.zero_disk_radius_mrad))
    crop_size = max(8, crop_size)

    cy, cx = int(center_yx[0]), int(center_yx[1])
    half = crop_size // 2
    y0, y1 = max(0, cy - half), min(data.shape[-2], cy + half)
    x0, x1 = max(0, cx - half), min(data.shape[-1], cx + half)
    return data[:, :, y0:y1, x0:x1]


def prepare_cae_dataset(data_path: str | Path, config: CAEPreprocessConfig) -> tuple[TensorDataset, tuple[int, int, int, int]]:
    data = load_dm4_data(data_path, transpose_axes=False)
    if data.ndim != 4:
        raise ValueError(f"Expected 4D data with shape (scan_y, scan_x, q_y, q_x), got {data.shape}.")

    if config.auto_crop:
        data = _auto_crop_4dstem(data, config)

    signal = hs.signals.Signal2D(data)
    target_shape = (data.shape[0], data.shape[1], config.rebin_cbed_size, config.rebin_cbed_size)
    signal = signal.rebin(new_shape=target_shape)
    rebinned = np.asarray(signal.data, dtype=np.float32)

    scan_y, scan_x, qy, qx = rebinned.shape
    patterns = rebinned.reshape(-1, 1, qy, qx)
    for i in range(patterns.shape[0]):
        patterns[i, 0] = normalize_standard(patterns[i, 0], eps=config.eps)

    indices = np.array(np.meshgrid(np.arange(scan_x), np.arange(scan_y))).T.reshape(-1, 2)
    dataset = TensorDataset(torch.from_numpy(patterns), torch.from_numpy(indices))
    return dataset, target_shape


def train_cae(
    model: nn.Module,
    dataset: TensorDataset,
    output_dir: str | Path,
    device: torch.device,
    batch_size: int = 32,
    epochs: int = 100,
    learning_rate: float = 1e-4,
    num_workers: int = 0,
) -> pd.DataFrame:
    output_dir = ensure_dir(output_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    model.to(device)

    rows = []
    for epoch in tqdm(range(1, epochs + 1), desc="CAE training"):
        model.train()
        running_loss = 0.0
        for x, _ in dataloader:
            x = x.to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, x)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
        mean_loss = running_loss / max(1, len(dataloader))
        rows.append({"epoch": epoch, "train_loss": mean_loss})

    log = pd.DataFrame(rows)
    log.to_csv(Path(output_dir) / "train_loss.csv", index=False)
    torch.save(model.state_dict(), Path(output_dir) / "cae_model.pt")
    return log


def reconstruct_cae(
    model: nn.Module,
    dataset: TensorDataset,
    data_shape: Sequence[int],
    output_dir: str | Path,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 0,
    save_npy: bool = True,
    save_hspy: bool = True,
    save_blo: bool = True,
) -> np.ndarray:
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.to(device)
    model.eval()

    outputs = []
    with torch.no_grad():
        for x, _ in tqdm(dataloader, desc="CAE reconstruction"):
            x = x.to(device=device, dtype=torch.float32)
            out = model(x).detach().cpu().numpy()
            outputs.append(out)

    reconstructed = np.concatenate(outputs, axis=0)
    scan_y, scan_x, qy, qx = map(int, data_shape)
    reconstructed = reconstructed.reshape(scan_y, scan_x, qy, qx)
    save_signal_stack(reconstructed, output_dir, save_npy=save_npy, save_hspy=save_hspy, save_blo=save_blo)
    return reconstructed


def run_cae_from_config(config: dict) -> None:
    set_seed(config.get("seed", None))
    device = get_device(config.get("device"))
    pp_cfg = CAEPreprocessConfig(**config.get("preprocess", {}))
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    save_cfg = config.get("save", {})

    for item in config["datasets"]:
        output_dir = ensure_dir(item["output_dir"])
        dataset, data_shape = prepare_cae_dataset(item["input_dm4"], pp_cfg)
        model = ConvolutionalAutoEncoder(
            input_size=int(model_cfg.get("input_size", pp_cfg.rebin_cbed_size)),
            latent_dim=int(model_cfg.get("latent_dim", 64)),
        )
        train_cae(
            model=model,
            dataset=dataset,
            output_dir=output_dir,
            device=device,
            batch_size=int(train_cfg.get("batch_size", 32)),
            epochs=int(train_cfg.get("epochs", 100)),
            learning_rate=float(train_cfg.get("learning_rate", 1e-4)),
            num_workers=int(train_cfg.get("num_workers", 0)),
        )
        reconstruct_cae(
            model=model,
            dataset=dataset,
            data_shape=data_shape,
            output_dir=output_dir,
            device=device,
            batch_size=int(train_cfg.get("batch_size", 32)),
            num_workers=int(train_cfg.get("num_workers", 0)),
            save_npy=bool(save_cfg.get("save_npy", True)),
            save_hspy=bool(save_cfg.get("save_hspy", True)),
            save_blo=bool(save_cfg.get("save_blo", True)),
        )
