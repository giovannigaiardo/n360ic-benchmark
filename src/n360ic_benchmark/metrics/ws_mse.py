from sphere.weights import erp_weights
from torch import Tensor


def ws_mse(x: Tensor, y: Tensor) -> Tensor:
    mse_map = (x - y).square()
    lat_w = erp_weights(x.shape[-2])
    return (mse_map * lat_w).mean()
