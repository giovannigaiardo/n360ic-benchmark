from dataclasses import dataclass
from pathlib import Path

import imageio.v3 as iio


@dataclass(frozen=True, slots=True)
class EncodeResult:
    bitstream: Path
    reconstruction: Path
    run_id: str
    codec: str
    qp: int | float | str
    seq_name: str

    @property
    def bitstream_bytes(self) -> int:
        return self.bitstream.stat().st_size

    @property
    def bitstream_bits(self) -> int:
        return self.bitstream_bytes * 8

    def shape(self) -> tuple[int, int]:
        props = iio.improps(self.reconstruction, extension=self.reconstruction.suffix)
        return props.shape[0], props.shape[1]

    def bpp(self) -> float:
        h, w = self.shape()
        num_pixels = h * w
        return self.bitstream_bits / num_pixels
