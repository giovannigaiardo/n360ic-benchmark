import numpy as np
import py360convert
from numpy.typing import DType, NDArray

VIEWPORT_THETAS = [-0.5, 0, 0.5, 1, -0.5, 0, 0.5, 1, -0.5, 0, 0.5, 1, 0, 0]
VIEWPORT_PHIS = [
    0,
    0,
    0,
    0,
    0.25,
    0.25,
    0.25,
    0.25,
    -0.25,
    -0.25,
    -0.25,
    -0.25,
    0.5,
    -0.5,
]
VIEWPORT_FOV = 0.6
VIEWPORT_SIZE = 171
VIEWPORT_OUT_HW = (VIEWPORT_SIZE, int(VIEWPORT_SIZE * 1.5))
_VP_H_FOV_DEG = VIEWPORT_FOV * 180.0
_VP_V_FOV_DEG = _VP_H_FOV_DEG * VIEWPORT_OUT_HW[0] / VIEWPORT_OUT_HW[1]


def viewport(
    img: NDArray[DType],
    theta: float,
    phi: float,
    fov_deg: float | tuple[float | int, float | int] = (_VP_H_FOV_DEG, _VP_V_FOV_DEG),
    out_hw=VIEWPORT_OUT_HW,
):
    pers = py360convert.e2p(
        img,
        fov_deg=fov_deg,
        u_deg=theta * 180.0,
        v_deg=phi * 180.0,
        out_hw=out_hw,
        mode="bilinear",
    )
    return pers


def viewports(img):
    return np.stack(
        [viewport(img, t, p) for t, p in zip(VIEWPORT_THETAS, VIEWPORT_PHIS)]
    )
