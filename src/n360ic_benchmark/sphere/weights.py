from functools import lru_cache

import torch


@lru_cache(maxsize=16)
def erp_weights(
    height: int,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    j = torch.arange(height, device=device, dtype=dtype)
    phi = (j + 0.5 - height / 2.0) * (torch.pi / height)
    lat_w = torch.cos(phi)
    lat_w = lat_w / lat_w.mean()
    return lat_w.view(1, 1, height, 1)
