import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

def visualize_kernel(
    sptial,
    freq,
    *,
    grid_spacing,
    name,
    row
    ax
):
    fig = ax.figure

    im = axes[row, 0].imshow(spatial, cmap="viridis", origin="lower")
    fig.colorbar(im, ax=axes[row, 0], shrink=0.75)
    ax[row, 0].set_title(f"{name}: space")

    fig.colorbar(im, ax=axes[row, 1], shrink=0.75)
    ax[row, 1].set_title(f"{name}: Fourier")
    ax[row, 2].set(xlabel="Displacement (grid units)", title=f"{name}: spatial profile")
    ax[row, 2].axhline(0, color="0.7", lw=0.8)
    ax[row, 3].set(xlabel="Frequency (cycles/grid unit)", title=f"{name}: Fourier profile")
    ax[row, 3].axhline(0, color="0.7", lw=0.8)

    return fig, ax
