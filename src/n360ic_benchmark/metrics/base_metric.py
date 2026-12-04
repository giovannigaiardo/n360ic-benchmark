from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Metric:
    name: str
    functor: Callable
    category: str  # FR - full-reference, NR - no-reference
    lower_is_better: bool = False

    def __post_init__(self) -> None:
        valid_categories = {"FR", "NR"}
        assert self.category in valid_categories, (
            f"Provided category [{self.category}] is invalid. Provide one of: {valid_categories}"
        )
