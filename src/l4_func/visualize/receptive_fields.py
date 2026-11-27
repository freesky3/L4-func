import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.animation import FuncAnimation

from src.l4_func.analysis.receptive_fields import calculate_receptive_field_fourier_power


def make_receptive_field_mosaic(
    w_thalamocortical_projection, # (L4_x, L4_y, Thal_x, Thal_y)
    border_spacing = 2
):
    n_side = w_thalamocortical_projection.shape[0]
    mosaic_size = n_side**2 + (n_side - 1) * border_spacing
    mosaic_canvas = np.full((mosaic_size, mosaic_size), np.nan)

    tiles = np.pad(
        w_thalamocortical_projection,
        ((0, 0), (0, 0), (0, border_spacing), (0, border_spacing)),
        mode="constant",
        constant_values=np.nan
    )

    mosaic_canvas = tiles.transpose(0, 2, 1, 3).reshape(
            n_side * (n_side + border_spacing),
            n_side * (n_side + border_spacing),
    )

    return mosaic_canvas[
        :n_side * (n_side + border_spacing) - border_spacing,
        :n_side * (n_side + border_spacing) - border_spacing
    ]

def visualize_receptive_field_mosaic(
    w_thalamocortical_projection,
    *,
    border_spacing = 2,
    cmap = "RdBu_r",
    vmin = None,
    vmax = None,
    ax = None
):
    mosaic_canvas = make_receptive_field_mosaic(w_thalamocortical_projection, border_spacing)

    if ax is None:
        fig, ax = plt.subplots(
            figsize = (8, 8),
            layout="constrained"
        )
    else:
        fig = ax.figure

    ax.imshow(
        np.ma.masked_invalid(mosaic_canvas),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        origin="upper",
        interpolation="nearest",
        aspect="equal",
    )

    ax.axis("off")

    return fig, ax


def visualize_receptive_field_fourier_power(
    w_thalamocortical_projection,
    * ,
    corp_size = None,
    ax = None
):
    power = calculate_receptive_field_fourier_power(
        w_thalamocortical_projection,
        crop_size
    )
    return visualize_receptive_field_mosaic(
        power,
        cmap = "magma",
        vmin = 0,
        ax = ax
    )

def visualize_receptive_field_evolution(
    w_trace
):
    indices = w_trace.shape[-1]
    limit = float(np.max(np.abs(w_trace)))
    fig, ax = plt.subplots(1, indices, figsize=(5 * len(indices), 5), layout="constrained")
    for i in np.arange(indices):
        visualize_receptive_field_mosaic(
            w_trace[..., i],
            vmin=-limit,
            vmax=limit,
            ax=ax[i]
        )
    return fig, ax

def animate_receptive_fields(
    w_trace,
    fps = 8
):
    indices = w_trace.shape[-1]
    limit = float(np.max(np.abs(w_trace)))
    fig, ax = visualize_receptive_field_mosaic(
        w_trace[..., 0],
        vmin=-limit,
        vmax=limit
    )
    image = ax.images[0]
    title = ax.set_title(f"Step {0}")

    def update(frame):
        image.set_data(np.ma.masked_invalid(
            make_receptive_field_mosaic(w_trace[..., frame])
        ))
        title.set_text(f"Step {frame}")
        return image, title

    animation = FuncAnimation(fig, update, frames=indices, interval=1000 / fps, blit=False)
    return fig, animation
