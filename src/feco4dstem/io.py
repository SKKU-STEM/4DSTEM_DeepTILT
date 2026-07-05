from __future__ import annotations

from pathlib import Path

import hyperspy.api as hs
import numpy as np
from PIL import Image

from .utils import ensure_dir, normalize_minmax


def load_dm4_data(path: str | Path, transpose_axes: bool = False) -> np.ndarray:
    """Load a DigitalMicrograph 4D-STEM dataset using HyperSpy.

    Expected output shape is (scan_y, scan_x, q_y, q_x). If your file loads as
    (q_y, q_x, scan_y, scan_x) or HyperSpy displays the SI axes reversed, set
    transpose_axes=True. This mirrors the behavior of the original script that
    used `hs.load(...).T.data` during DCNN inference.
    """
    signal = hs.load(str(path))
    if transpose_axes:
        signal = signal.T
    return np.asarray(signal.data)


def save_signal_stack(
    data: np.ndarray,
    output_dir: str | Path,
    basename: str = "reconstructed_sig",
    save_npy: bool = True,
    save_hspy: bool = True,
    save_blo: bool = True,
) -> None:
    """Save reconstructed 4D-STEM stack in several convenient formats."""
    output_dir = ensure_dir(output_dir)
    if save_npy:
        np.save(output_dir / f"{basename}.npy", data)

    signal = hs.signals.Signal2D(data)
    scaled = normalize_minmax(signal.data) * 255.0
    signal_uint8 = hs.signals.Signal2D(scaled.astype(np.uint8))

    if save_hspy:
        signal_uint8.save(str(output_dir / f"{basename}.hspy"), overwrite=True)

    if save_blo:
        try:
            signal_uint8.save(str(output_dir / f"{basename}.blo"), overwrite=True)
        except Exception:
            # Some axis orders are rejected by the BLO writer; transpose is a common fix.
            signal_uint8.T.save(str(output_dir / f"{basename}.blo"), overwrite=True)


def save_rgb_tif(rgb: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(path)
