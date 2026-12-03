"""Helpers for visualizing experimental results."""

from __future__ import annotations

from typing import Any

import plotly.express as px
from plotly.graph_objects import Figure


def fig_from_image(image: Any) -> Figure:
    fig = px.imshow(
        image,
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    return fig
