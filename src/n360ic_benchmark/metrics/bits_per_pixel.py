from pathlib import Path

import imageio.v3 as iio
import pandas as pd


def compute_bpp(row: pd.Series) -> float:
    bitstream = Path(row["bitstream"]).expanduser()
    reconstruction = Path(row["reconstruction"]).expanduser()
    props = iio.improps(reconstruction, extension=reconstruction.suffix)

    h, w = props.shape[:2]

    return bitstream.stat().st_size * 8 / (h * w)
