from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class CTC360(Dataset):
    SCHEMA = {
        "seq_name",
        "codec",
        "qp",
        "reference",
        "reconstruction",
        "bitstream",
        "run_id",
    }
    HEIGHT: int = 512
    WIDTH: int = 1024
    CHANNELS: int = 3
    NUM_PIXELS: int = HEIGHT * WIDTH

    PATHLIKE_COLS = ("reference", "reconstruction", "bitstream")

    def __init__(self, manifest: str | Path):
        self.manifest = Path(manifest).expanduser().resolve()

        self.df = pd.read_csv(
            self.manifest,
            dtype={
                "seq_name": "string",
                "codec": "string",
                "run_id": "string",
                "reference": "string",
                "reconstruction": "string",
                "bitstream": "string",
            },
        ).reset_index(drop=True)

        missing = self.SCHEMA - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing manifest columns: {sorted(missing)}")

        for column in self.PATHLIKE_COLS:
            if self.df[column].isna().any() or self.df[column].str.strip().eq("").any():
                raise ValueError(f"Column {column!r} contains empty paths")

            self.df[column] = self.df[column].map(self._resolve_path)

    def _resolve_path(self, value: str) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = self.root / path
        return path.resolve()

    def _load_img(self, path: Path | str) -> torch.Tensor:
        path = Path(path)
        img = iio.imread(path, extension=path.suffix)
        if img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]

        expected_shape = (self.HEIGHT, self.WIDTH, self.CHANNELS)
        assert img.shape == expected_shape and img.dtype == np.uint8, (
            f"Invalid image {path}: expected {expected_shape} uint8, got {img.shape} {img.dtype}"
        )

        return (
            torch.from_numpy(img).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0)
        )

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, str | float]]:
        row = self.df.iloc[index]

        x_path, y_path = row["reconstruction"], row["reference"]
        x = self._load_img(x_path)
        y = self._load_img(y_path)

        meta = self.df.iloc[index][["seq_name", "codec", "qp", "bpp"]].to_dict()
        return x, y, meta

    def __len__(self) -> int:
        return len(self.df)
