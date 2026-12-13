import math

from sphere.weights import erp_weights
from torch import Tensor


def dist_to_db(dist: float, max_val: float = 1.0, max_db: float = 100) -> float:
    min_dist = (max_val**2) * (10 ** (-max_db / 10))
    dist = max(float(dist), min_dist)
    return 10 * math.log10((max_val**2) / dist)


def ws_psnr(x: Tensor, y: Tensor) -> Tensor:
    mse_map = (x - y).square()
    lat_w = erp_weights(x.shape[-2])
    return dist_to_db((mse_map * lat_w).mean())
