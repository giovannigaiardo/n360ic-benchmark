from functools import lru_cache

import numpy as np
from numpy.typing import DTypeLike, NDArray


@lru_cache(maxsize=64)
def erp_weights(
    height: int,
    dtype: DTypeLike = np.float64,
) -> NDArray[np.floating]:
    j = np.arange(height, dtype=dtype)
    weights = np.cos((j + 0.5 - height / 2.0) * (np.pi / height))
    weights.setflags(write=False)
    return weights
