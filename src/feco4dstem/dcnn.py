from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18, resnet34
from tqdm import tqdm

from .io import load_dm4_data, save_rgb_tif
from .utils import ensure_dir, get_device, normalize_minmax, range_from_config, set_seed


class MultiTaskResNet(nn.Module):
    """ResNet-based multi-head classifier for phase, x-tilt, y-tilt, and rotation."""

    def __init__(
        self,
        labels: Sequence[str],
        x_tilt_values: Sequence[int],
        y_tilt_values: Sequence[int],
        backbone: str = "resnet34",
        input_channels: int = 1,
        rotation_classes: int = 181,
    ):
        super().__init__()
        self.labels = list(labels)
        self.x_tilt_values = list(x_tilt_values)
        self.y_tilt_values = list(y_tilt_values)
        self.rotation_classes = int(rotation_classes)
        self.phase_len = len(self.labels)
        self.x_tilt_len = len(self.x_tilt_values)
        self.y_tilt_len = len(self.y_tilt_values)
        n_classes = self.phase_len + self.x_tilt_len + self.y_tilt_len + self.rotation_classes

        if backbone == "resnet18":
            model = resnet18(num_classes=n_classes, norm_layer=nn.InstanceNorm2d)
        elif backbone == "resnet34":
            model = resnet34(num_classes=n_classes, norm_layer=nn.InstanceNorm2d)
        else:
            raise ValueError("backbone must be 'resnet18' or 'resnet34'.")

        model.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(x)
        phase = out[:, : self.phase_len]
        x_tilt = out[:, self.phase_len : self.phase_len + self.x_tilt_len]
        y0 = self.phase_len + self.x_tilt_len
        y1 = y0 + self.y_tilt_len
        y_tilt = out[:, y0:y1]
        rotation = out[:, y1:]
        return phase, x_tilt, y_tilt, rotation


@dataclass
class DCNNPreprocessConfig:
    resize_before_crop: int = 231
    center_crop: int = 140
    resize_after_crop: int = 192
    random_translate: float = 0.01
    max_random_rotation_deg: int = 90
    max_log_augmentation_count: int = 30
    gaussian_noise_sigma: tuple[float, float] = (1e-6, 1e-5)


def _parse_tilt_from_filename(path: str | Path) -> tuple[int, int]:
    stem = Path(path).stem
    tokens = stem.split("_")
    if len(tokens) < 2:
        raise ValueError(f"Cannot parse x/y tilt from filename: {path}")
    return int(tokens[0]), int(tokens[1])


class SimulatedNBEDDataset(Dataset):
    """Dataset for simulated NBED images arranged as train_dataset/<phase>/<x>_<y>_*.png."""

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        labels: Sequence[str],
        x_tilt_values: Sequence[int],
        y_tilt_values: Sequence[int],
        transform: T.Compose,
        preprocess_config: DCNNPreprocessConfig,
        zero_label: str = "Zero",
    ):
        self.image_paths = [Path(p) for p in image_paths]
        self.labels = list(labels)
        self.x_tilt_values = list(x_tilt_values)
        self.y_tilt_values = list(y_tilt_values)
        self.transform = transform
        self.cfg = preprocess_config
        self.zero_label = zero_label

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        phase_name = img_path.parent.name
        phase_idx = self.labels.index(phase_name)
        x_tilt_mrad, y_tilt_mrad = _parse_tilt_from_filename(img_path)
        x_idx = self.x_tilt_values.index(x_tilt_mrad)
        y_idx = self.y_tilt_values.index(y_tilt_mrad)

        img = Image.open(img_path).convert("L")
        rot_angle = int(np.random.randint(-self.cfg.max_random_rotation_deg, self.cfg.max_random_rotation_deg + 1))
        img = img.rotate(rot_angle)
        arr = np.asarray(img, dtype=np.float32)

        log_count = int(np.random.randint(self.cfg.max_log_augmentation_count + 1))
        noise_values = tuple(self.cfg.gaussian_noise_sigma)
        for _ in range(log_count):
            arr = normalize_minmax(arr)
            arr = np.log1p(arr)
            if np.random.random() < 0.5 and len(noise_values) > 0:
                sigma = float(noise_values[np.random.randint(len(noise_values))])
                arr = arr + np.random.randn(*arr.shape).astype(np.float32) * sigma

        arr = (normalize_minmax(arr) * 255).astype(np.uint8)
        img = Image.fromarray(arr)
        x = self.transform(img)
        x = normalize_tensor_minmax(x)

        if phase_name == self.zero_label:
            rot_angle = 0
        rot_idx = rot_angle + self.cfg.max_random_rotation_deg
        return x, phase_idx, x_idx, y_idx, rot_idx


def normalize_tensor_minmax(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mn = torch.amin(x)
    mx = torch.amax(x)
    if float(mx - mn) < eps:
        return torch.zeros_like(x)
    return (x - mn) / (mx - mn)


def build_train_transform(cfg: DCNNPreprocessConfig) -> T.Compose:
    return T.Compose(
        [
            T.Resize(cfg.resize_before_crop),
            T.RandomAffine(
                degrees=0,
                translate=(cfg.random_translate, cfg.random_translate),
                interpolation=T.InterpolationMode.BILINEAR,
            ),
            T.CenterCrop(cfg.center_crop),
            T.Resize(cfg.resize_after_crop),
            T.PILToTensor(),
            T.ConvertImageDtype(torch.float32),
        ]
    )


def collect_training_images(dataset_dir: str | Path, labels: Sequence[str]) -> list[Path]:
    dataset_dir = Path(dataset_dir)
    paths: list[Path] = []
    for label in labels:
        label_dir = dataset_dir / label
        if not label_dir.exists():
            raise FileNotFoundError(f"Missing label directory: {label_dir}")
        for p in sorted(label_dir.iterdir()):
            if p.suffix.lower() in {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}:
                paths.append(p)
    if not paths:
        raise FileNotFoundError(f"No image files found in {dataset_dir}")
    return paths


def make_dataloaders(
    dataset_dir: str | Path,
    labels: Sequence[str],
    x_tilt_values: Sequence[int],
    y_tilt_values: Sequence[int],
    cfg: DCNNPreprocessConfig,
    batch_size: int,
    num_workers: int,
    train_fraction: float = 0.8,
) -> tuple[DataLoader, DataLoader]:
    image_paths = collect_training_images(dataset_dir, labels)
    np.random.shuffle(image_paths)
    split = int(len(image_paths) * train_fraction)
    transform = build_train_transform(cfg)
    train_ds = SimulatedNBEDDataset(image_paths[:split], labels, x_tilt_values, y_tilt_values, transform, cfg)
    valid_ds = SimulatedNBEDDataset(image_paths[split:], labels, x_tilt_values, y_tilt_values, transform, cfg)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, valid_loader


def _epoch_pass(
    model: MultiTaskResNet,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: optim.Optimizer | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    totals = {k: 0.0 for k in ["loss", "loss_phase", "loss_x_tilt", "loss_y_tilt", "loss_rotation"]}
    correct = {k: 0 for k in ["phase", "x_tilt", "y_tilt", "rotation"]}
    errors = {k: 0.0 for k in ["x_tilt", "y_tilt", "rotation"]}
    n_samples = 0

    for x, y_phase, y_x, y_y, y_rot in loader:
        x = x.to(device=device, dtype=torch.float32)
        y_phase = y_phase.to(device=device, dtype=torch.long)
        y_x = y_x.to(device=device, dtype=torch.long)
        y_y = y_y.to(device=device, dtype=torch.long)
        y_rot = y_rot.to(device=device, dtype=torch.long)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
        pred_phase, pred_x, pred_y, pred_rot = model(x)
        losses = {
            "loss_phase": criterion(pred_phase, y_phase),
            "loss_x_tilt": criterion(pred_x, y_x),
            "loss_y_tilt": criterion(pred_y, y_y),
            "loss_rotation": criterion(pred_rot, y_rot),
        }
        loss = sum(losses.values())
        if is_train:
            loss.backward()
            optimizer.step()

        bs = x.shape[0]
        n_samples += bs
        totals["loss"] += float(loss.item()) * bs
        for key, val in losses.items():
            totals[key] += float(val.item()) * bs

        cls_phase = pred_phase.argmax(dim=1)
        cls_x = pred_x.argmax(dim=1)
        cls_y = pred_y.argmax(dim=1)
        cls_rot = pred_rot.argmax(dim=1)
        correct["phase"] += int((cls_phase == y_phase).sum().item())
        correct["x_tilt"] += int((cls_x == y_x).sum().item())
        correct["y_tilt"] += int((cls_y == y_y).sum().item())
        correct["rotation"] += int((cls_rot == y_rot).sum().item())
        errors["x_tilt"] += torch.abs(cls_x - y_x).float().sum().item()
        errors["y_tilt"] += torch.abs(cls_y - y_y).float().sum().item()
        errors["rotation"] += torch.abs(cls_rot - y_rot).float().sum().item()

    metrics = {key: val / max(1, n_samples) for key, val in totals.items()}
    for key, val in correct.items():
        metrics[f"acc_{key}_percent"] = 100.0 * val / max(1, n_samples)
    for key, val in errors.items():
        metrics[f"err_{key}_class"] = val / max(1, n_samples)
    return metrics


def train_dcnn_from_config(config: dict) -> None:
    set_seed(config.get("seed", None))
    device = get_device(config.get("device"))
    labels = config["labels"]
    x_values = range_from_config(config["x_tilt_mrad"])
    y_values = range_from_config(config["y_tilt_mrad"])
    pp = DCNNPreprocessConfig(**config.get("preprocess", {}))
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    output_dir = ensure_dir(config.get("output_dir", "results/dcnn_train"))

    train_loader, valid_loader = make_dataloaders(
        dataset_dir=config["training_data_dir"],
        labels=labels,
        x_tilt_values=x_values,
        y_tilt_values=y_values,
        cfg=pp,
        batch_size=int(train_cfg.get("batch_size", 256)),
        num_workers=int(train_cfg.get("num_workers", 0)),
        train_fraction=float(train_cfg.get("train_fraction", 0.8)),
    )
    model = MultiTaskResNet(
        labels=labels,
        x_tilt_values=x_values,
        y_tilt_values=y_values,
        backbone=model_cfg.get("backbone", "resnet34"),
        input_channels=int(model_cfg.get("input_channels", 1)),
        rotation_classes=int(model_cfg.get("rotation_classes", 181)),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=float(train_cfg.get("learning_rate", 1e-3)))

    rows = []
    epochs = int(train_cfg.get("epochs", 100))
    save_every = int(train_cfg.get("save_every", 1))
    for epoch in tqdm(range(1, epochs + 1), desc="DCNN training"):
        train_metrics = _epoch_pass(model, train_loader, device, criterion, optimizer)
        with torch.no_grad():
            valid_metrics = _epoch_pass(model, valid_loader, device, criterion, None)
        row = {"epoch": epoch}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"valid_{k}": v for k, v in valid_metrics.items()})
        rows.append(row)
        pd.DataFrame(rows).to_csv(output_dir / "train_log.csv", index=False)
        if epoch % save_every == 0:
            torch.save(model.state_dict(), output_dir / f"model_epoch{epoch:03d}.pt")


class DM4InferenceDataset(Dataset):
    def __init__(self, data_path: str | Path, transpose_axes: bool = True):
        data = load_dm4_data(data_path, transpose_axes=transpose_axes).astype(np.float32)
        if data.ndim != 4:
            raise ValueError(f"Expected 4D data, got shape {data.shape} from {data_path}")
        self.scan_y, self.scan_x, self.qy, self.qx = data.shape
        self.patterns = data.reshape(-1, self.qy, self.qx)

    def __len__(self) -> int:
        return self.patterns.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        arr = normalize_minmax(self.patterns[idx])
        return torch.from_numpy(arr[None, ...]).float()


def _blue_white_red(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    center = 0.5 * (vmin + vmax)
    rgb = np.ones((*values.shape, 3), dtype=np.float32) * 255.0
    pos = values > center
    neg = values < center
    rgb[pos, 1] = 255.0 * (1.0 - (values[pos] - center) / max(1e-8, vmax - center))
    rgb[pos, 2] = rgb[pos, 1]
    rgb[neg, 0] = 255.0 * (1.0 - (center - values[neg]) / max(1e-8, center - vmin))
    rgb[neg, 1] = rgb[neg, 0]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def phase_rgb(phase_index: np.ndarray, n_phase: int) -> np.ndarray:
    palette = np.array(
        [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [255, 0, 255],
            [0, 255, 255],
        ],
        dtype=np.uint8,
    )
    out = np.zeros((*phase_index.shape, 3), dtype=np.uint8)
    for i in range(n_phase):
        out[phase_index == i] = palette[i % len(palette)]
    return out


def infer_maps(
    model: MultiTaskResNet,
    data_path: str | Path,
    output_dir: str | Path,
    device: torch.device,
    batch_size: int = 32,
    transpose_axes: bool = True,
) -> None:
    output_dir = ensure_dir(output_dir)
    dataset = DM4InferenceDataset(data_path, transpose_axes=transpose_axes)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.to(device)
    model.eval()

    phase_list, x_list, y_list, rot_list = [], [], [], []
    with torch.no_grad():
        for x in tqdm(loader, desc=f"Inference: {Path(data_path).name}"):
            pred_phase, pred_x, pred_y, pred_rot = model(x.to(device=device, dtype=torch.float32))
            phase_list.append(pred_phase.argmax(dim=1).cpu().numpy())
            x_list.append(pred_x.argmax(dim=1).cpu().numpy())
            y_list.append(pred_y.argmax(dim=1).cpu().numpy())
            rot_list.append(pred_rot.argmax(dim=1).cpu().numpy())

    phase_idx = np.concatenate(phase_list).reshape(dataset.scan_y, dataset.scan_x)
    x_idx = np.concatenate(x_list).reshape(dataset.scan_y, dataset.scan_x)
    y_idx = np.concatenate(y_list).reshape(dataset.scan_y, dataset.scan_x)
    rot_idx = np.concatenate(rot_list).reshape(dataset.scan_y, dataset.scan_x)

    x_mrad = np.asarray(model.x_tilt_values, dtype=np.float32)[x_idx]
    y_mrad = np.asarray(model.y_tilt_values, dtype=np.float32)[y_idx]
    rot_deg = rot_idx.astype(np.float32) - (model.rotation_classes // 2)

    np.save(output_dir / "phase_index.npy", phase_idx)
    np.save(output_dir / "x_tilt_mrad.npy", x_mrad)
    np.save(output_dir / "y_tilt_mrad.npy", y_mrad)
    np.save(output_dir / "rotation_deg.npy", rot_deg)

    save_rgb_tif(phase_rgb(phase_idx, len(model.labels)), output_dir / "phase_rgb.tif")
    save_rgb_tif(_blue_white_red(x_mrad, min(model.x_tilt_values), max(model.x_tilt_values)), output_dir / "x_tilt_rgb.tif")
    save_rgb_tif(_blue_white_red(y_mrad, min(model.y_tilt_values), max(model.y_tilt_values)), output_dir / "y_tilt_rgb.tif")
    save_rgb_tif(_blue_white_red(rot_deg, -(model.rotation_classes // 2), model.rotation_classes // 2), output_dir / "rotation_rgb.tif")


def infer_dcnn_from_config(config: dict) -> None:
    device = get_device(config.get("device"))
    labels = config["labels"]
    x_values = range_from_config(config["x_tilt_mrad"])
    y_values = range_from_config(config["y_tilt_mrad"])
    model_cfg = config["model"]
    model = MultiTaskResNet(
        labels=labels,
        x_tilt_values=x_values,
        y_tilt_values=y_values,
        backbone=model_cfg.get("backbone", "resnet34"),
        input_channels=int(model_cfg.get("input_channels", 1)),
        rotation_classes=int(model_cfg.get("rotation_classes", 181)),
    )
    state = torch.load(model_cfg["weights"], map_location="cpu")
    model.load_state_dict(state)

    data_cfg = config.get("data", {})
    for item in data_cfg["datasets"]:
        infer_maps(
            model=model,
            data_path=item["input_dm4"],
            output_dir=item["output_dir"],
            device=device,
            batch_size=int(data_cfg.get("batch_size", 32)),
            transpose_axes=bool(data_cfg.get("transpose_axes", True)),
        )
