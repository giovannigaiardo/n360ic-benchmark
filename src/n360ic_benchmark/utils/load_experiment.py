from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import pandas as pd

from n360ic_benchmark.adapters.encode_result import EncodeResult
from n360ic_benchmark.metrics.bits_per_pixel import compute_bpp


class ExperimentAdapter(Protocol):
    def discover_encode_results(self, root: Path) -> Iterator[EncodeResult]: ...


def load_experiment(
    experiment_root: str | Path,
    adapter: ExperimentAdapter,
    source_map: dict,
    output_csv,
) -> pd.DataFrame:
    experiment_root = Path(experiment_root)
    df = pd.DataFrame([exp for exp in adapter.discover_encode_results(experiment_root)])
    df["reference"] = df["seq_name"].map(source_map)
    df["bpp"] = df.apply(compute_bpp, axis=1)

    df.to_csv(output_csv)
    return df
