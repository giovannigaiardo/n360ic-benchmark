from argparse import ArgumentParser
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from n360ic_benchmark.data.ctc360 import CTC360
from n360ic_benchmark.metrics.base_metric import Metric
from n360ic_benchmark.metrics.catalog import METRICS


def determine_compute_function(metric_category: str) -> Callable:
    return {
        "FR": compute_full_reference,
        "NR": compute_no_reference,
    }[metric_category]


def compute_full_reference(
    metric_functor: Callable,
    distorted_images: torch.Tensor,
    reference_images: torch.Tensor,
) -> torch.Tensor:
    return metric_functor(distorted_images, reference_images).detach().cpu()


def compute_no_reference(
    metric_functor: Callable,
    distorted_images: torch.Tensor,
    _,
) -> torch.Tensor:
    return metric_functor(distorted_images).detach().cpu()


def to_python_scalar(value):
    """Convert scalar tensors / NumPy scalars to Python values."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"Expected scalar metadata, got shape {value.shape}")
        return value.item()

    if hasattr(value, "item"):
        return value.item()

    return value


@torch.inference_mode()
def evaluate_ctc360(
    loader: DataLoader,
    selected_metrics: list[Metric],
    device: str,
) -> pd.DataFrame:
    r"""Evaluates all selected metrics on the DataLoader in a single pass."""
    assert isinstance(loader, DataLoader), "Expect loader to be DataLoader class"

    records = []
    for distorted_images, reference_images, meta in tqdm(
        loader, ncols=80, desc="Evaluating CTC360"
    ):
        distorted_images = distorted_images.to(device, non_blocking=True)
        reference_images = reference_images.to(device, non_blocking=True)
        batch_size = distorted_images.shape[0]

        batch_scores: dict[str, list[float]] = {}
        for metric in selected_metrics:
            compute_fn = determine_compute_function(metric.category)
            metric_score = compute_fn(
                metric.functor,
                distorted_images,
                reference_images,
            )
            batch_scores[metric.name] = metric_score.view(-1).tolist()

        for i in range(batch_size):
            row = {
                "seq_name": to_python_scalar(meta["seq_name"][i]),
                "codec": to_python_scalar(meta["codec"][i]),
                "qp": to_python_scalar(meta["qp"][i]),
                "bpp": float(to_python_scalar(meta["bpp"][i])),
            }
            for metric in selected_metrics:
                row[metric.name] = batch_scores[metric.name][i]
            records.append(row)

    return pd.DataFrame(records)


def main(csv_path: str | Path, output_dir: str | Path):
    dataset = CTC360(manifest=csv_path)
    device = "mps"
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False
    )

    results = evaluate_ctc360(
        loader=loader,
        selected_metrics=METRICS,
        device=device,
    )
    metric_cols = [m.name for m in METRICS]
    keys = ["codec", "qp"]
    grouped = results.groupby(keys, as_index=False, dropna=False)

    summary = grouped[["bpp", *metric_cols]].mean()

    counts = grouped.agg(
        n_images=("seq_name", "size"),
        n_sequences=("seq_name", "nunique"),
    )

    summary = (
        summary.merge(counts, on=keys, validate="one_to_one")
        .sort_values(["codec", "bpp"])
        .reset_index(drop=True)
    )
    output_dir.mkdir(exist_ok=True, parents=True)
    results.to_csv(output_dir / "per_image.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)

    display_cols = [
        "codec",
        "qp",
        "n_images",
        "bpp",
        "WS-PSNR",
        "WS-SSIM",
        "LPIPS-vgg",
        "DISTS",
    ]

    print(
        summary[display_cols].to_string(
            index=False,
            float_format=lambda value: f"{value:.6g}",
        )
    )
    print(f"\nSaved results to {output_dir.resolve()}")


def get_parser() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser


if __name__ == "__main__":
    args = get_parser().parse_args()
    main(args.manifest, args.output_dir)
