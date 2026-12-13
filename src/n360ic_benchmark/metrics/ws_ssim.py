import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from sphere.weights import erp_weights
from torch import Tensor


def ws_ssim(
    x: Tensor,
    y: Tensor,
    max_val: float = 1.0,
    gaussian_weights: bool = True,
    sigma: float = 1.5,
    use_sample_covariance: bool = False,
    win_size: int | None = None,
) -> float:
    """
    Computes WS-SSIM for PyTorch tensors of shape (B, C, H, W), (C, H, W), or (H, W).
    """
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch: {x.shape} vs {y.shape}")
    if x.ndim not in (2, 3, 4):
        raise ValueError(
            f"Expected 2D (HW), 3D (CHW), or 4D (BCHW) tensor, got {x.ndim}D"
        )

    x_np = x.detach().to(device="cpu", dtype=torch.float64).numpy()
    y_np = y.detach().to(device="cpu", dtype=torch.float64).numpy()

    if x_np.ndim == 2:
        x_np, y_np = x_np[None, ...], y_np[None, ...]
        ch_axis = None
    else:
        if x_np.ndim == 3:
            x_np, y_np = x_np[None, ...], y_np[None, ...]
        # (B, C, H, W) -> (B, H, W, C)
        x_np = np.moveaxis(x_np, 1, -1)
        y_np = np.moveaxis(y_np, 1, -1)
        if x_np.shape[-1] == 1:
            x_np, y_np = x_np[..., 0], y_np[..., 0]
            ch_axis = None
        else:
            ch_axis = -1

    if win_size is None:
        win_size = 11 if gaussian_weights else 7
    pad = (win_size - 1) // 2

    h = x_np.shape[1]
    lat_w = erp_weights(h)
    lat_w_np = lat_w.detach().to(device="cpu", dtype=torch.float64).numpy()
    if pad > 0:
        lat_w_np = lat_w_np[pad:-pad]

    lat_w_np = lat_w_np[:, None, None] if ch_axis is not None else lat_w_np[:, None]

    scores = []
    for img_x, img_y in zip(x_np, y_np):
        _, ssim_map = ssim(
            img_x,
            img_y,
            data_range=max_val,
            channel_axis=ch_axis,
            gaussian_weights=gaussian_weights,
            sigma=sigma,
            use_sample_covariance=use_sample_covariance,
            win_size=win_size,
            full=True,
        )
        if pad > 0:
            ssim_map = ssim_map[pad:-pad, pad:-pad]
        scores.append(float((ssim_map * lat_w_np).mean()))

    return float(np.mean(scores))
