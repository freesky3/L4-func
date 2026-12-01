import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

from src.l4_func.analysis.receptive_fields import calculate_receptive_field_fourier_power


def make_mosaic(w, gap=2):
    """把 4D 权重 (L4_x, L4_y, Thal_x, Thal_y) 拼成 2D 大图，间隙用 NaN 留白。"""
    nx, ny, tx, ty = w.shape
    tiles = np.pad(w, ((0, 0), (0, 0), (0, gap), (0, gap)), constant_values=np.nan)
    canvas = tiles.transpose(0, 2, 1, 3).reshape(nx * (tx + gap), ny * (ty + gap))
    return canvas[:-gap, :-gap] if gap > 0 else canvas


def plot_rf_mosaic(w, cmap="RdBu_r", vmin=None, vmax=None):
    if vmin is None and vmax is None:
        limit = float(np.max(np.abs(w)))
        vmin, vmax = -limit, limit

    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    ax.imshow(make_mosaic(w), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.axis("off")
    return fig, ax


def plot_rf_fourier_power(w, crop_size=11):
    power = calculate_receptive_field_fourier_power(w, crop_size)
    return plot_rf_mosaic(power, cmap="magma", vmin=0)


def plot_rf_evolution(w_trace, n_panels=5, step_per_record=1):
    idx = np.linspace(0, w_trace.shape[-1] - 1, n_panels, dtype=int)
    limit = float(np.max(np.abs(w_trace)))

    fig, axes = plt.subplots(1, len(idx), figsize=(4 * len(idx), 4), layout="constrained")
    for ax, t in zip(np.atleast_1d(axes), idx):
        ax.imshow(make_mosaic(w_trace[..., t]), cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
        ax.axis("off")
        ax.set_title(f"Step {t * step_per_record}")

    return fig, axes


def animate_rf(w_trace, fps=8, step_per_record=1):
    n_frames = w_trace.shape[-1]
    limit = float(np.max(np.abs(w_trace)))

    fig, ax = plot_rf_mosaic(w_trace[..., 0], vmin=-limit, vmax=limit)
    im = ax.images[0]
    ax.set_title("Step 0")

    def update(frame):
        im.set_data(make_mosaic(w_trace[..., frame]))
        ax.set_title(f"Step {frame * step_per_record}")

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps)
    return fig, anim
