from collections.abc import Iterator
from pathlib import Path
from re import search

from n360ic_benchmark.adapters.encode_result import EncodeResult

COOL_CHIC_PATTERN = (
    r"(?P<codec>[a-zA-Z0-9_-]+?)_(?P<qp>\d\.\de[-+]\d{2})_(?P<seq_name>[^\/\.]+)"
)


class CoolChicAdapter:
    def __init__(self):
        super().__init__()

    def discover_encode_results(
        self,
        job_dir: Path | str,
    ) -> Iterator[EncodeResult]:
        job_dir = Path(job_dir).resolve()
        for root, _, files in job_dir.walk():
            cool = next((root / f for f in files if f.endswith(".cool")), None)
            png = next(
                (root / f for f in files if "decoded" in f and f.endswith(".png")), None
            )

            if cool is not None and png is not None:
                codec, qp, seq_name = search(
                    COOL_CHIC_PATTERN, cool.as_posix()
                ).groups()
                yield EncodeResult(
                    bitstream=cool,
                    reconstruction=png,
                    run_id=job_dir.name,
                    codec=codec,
                    qp=float(qp),
                    seq_name=seq_name,
                )
