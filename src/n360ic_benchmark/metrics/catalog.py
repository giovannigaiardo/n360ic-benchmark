import functools

import piq

from n360ic_benchmark.metrics.base_metric import Metric
from n360ic_benchmark.metrics.ws_mse import ws_mse
from n360ic_benchmark.metrics.ws_psnr import ws_psnr
from n360ic_benchmark.metrics.ws_ssim import ws_ssim

device = "cuda"

METRICS = {
    # --- Planar Signal/Structural Full-Reference ---
    "WS-MSE": Metric(
        "WS-MSE",
        functools.partial(ws_mse),
        "FR",
        True,
    ),
    "PSNR": Metric(
        "PSNR",
        functools.partial(piq.psnr, data_range=1.0, reduction="none"),
        "FR",
        False,
    ),
    "WS-PSNR": Metric(
        "WS-PSNR",
        functools.partial(ws_psnr),
        "FR",
        False,
    ),
    "SSIM": Metric(
        "SSIM",
        functools.partial(piq.ssim, data_range=1.0, reduction="none"),
        "FR",
        False,
    ),
    "WS-SSIM": Metric(
        "WS-SSIM",
        functools.partial(ws_ssim),
        "FR",
        False,
    ),
    "MS-SSIM": Metric(
        "MS-SSIM",
        functools.partial(piq.multi_scale_ssim, data_range=1.0, reduction="none"),
        "FR",
        False,
    ),
    "IW-SSIM": Metric(
        "IW-SSIM",
        functools.partial(
            piq.information_weighted_ssim, data_range=1.0, reduction="none"
        ),
        "FR",
        False,
    ),
    "VIFp": Metric(
        "VIFp",
        functools.partial(piq.vif_p, data_range=1.0, reduction="none"),
        "FR",
        False,
    ),
    "FSIM": Metric(
        "FSIM",
        functools.partial(piq.fsim, data_range=1.0, chromatic=False, reduction="none"),
        "FR",
        False,
    ),
    "FSIMc": Metric(
        "FSIMc",
        functools.partial(piq.fsim, data_range=1.0, chromatic=True, reduction="none"),
        "FR",
        False,
    ),
    "VSI": Metric(
        "VSI",
        functools.partial(piq.vsi, data_range=1.0, reduction="none"),
        "FR",
        False,
    ),
    "SR-SIM": Metric(
        "SR-SIM",
        functools.partial(piq.srsim, data_range=1.0, chromatic=False, reduction="none"),
        "FR",
        False,
    ),
    "SR-SIMc": Metric(
        "SR-SIMc",
        functools.partial(piq.srsim, data_range=1.0, chromatic=True, reduction="none"),
        "FR",
        False,
    ),
    "HaarPSI": Metric(
        "HaarPSI",
        functools.partial(piq.haarpsi, data_range=1.0, reduction="none"),
        "FR",
        False,
    ),
    "DSS": Metric(
        "DSS",
        functools.partial(piq.dss, data_range=1.0, reduction="none"),
        "FR",
        False,
    ),
    # --- Planar Error/Deviation Full-Reference (Lower is Better) ---
    "GMSD": Metric(
        "GMSD",
        functools.partial(piq.gmsd, data_range=1.0, reduction="none"),
        "FR",
        lower_is_better=True,
    ),
    "MS-GMSD": Metric(
        "MS-GMSD",
        functools.partial(piq.multi_scale_gmsd, data_range=1.0, reduction="none"),
        "FR",
        True,
    ),
    "MS-GMSDc": Metric(
        "MS-GMSDc",
        functools.partial(
            piq.multi_scale_gmsd, data_range=1.0, chromatic=True, reduction="none"
        ),
        "FR",
        True,
    ),
    "MDSI": Metric(
        "MDSI",
        functools.partial(piq.mdsi, data_range=1.0, reduction="none"),
        "FR",
        True,
    ),
    # --- Deep Perceptual Full-Reference (Lower is Better, Stateful nn.Modules) ---
    "LPIPS-vgg": Metric(
        "LPIPS-vgg",
        piq.LPIPS(replace_pooling=False, reduction="none").to(device).eval(),
        "FR",
        True,
    ),
    "DISTS": Metric("DISTS", piq.DISTS(reduction="none").to(device).eval(), "FR", True),
    "PieAPP": Metric(
        "PieAPP",
        piq.PieAPP(data_range=1.0, reduction="none", enable_grad=False)
        .to(device)
        .eval(),
        "FR",
        True,
    ),
    # --- No-Reference (Evaluated on Reconstructed Image 'x' Only) ---
    "BRISQUE": Metric(
        "BRISQUE",
        functools.partial(piq.brisque, data_range=1.0, reduction="none"),
        "NR",
        True,
    ),
    "CLIPIQA": Metric(
        "CLIPIQA", piq.CLIPIQA(data_range=1.0).to(device).eval(), "NR", False
    ),
}
