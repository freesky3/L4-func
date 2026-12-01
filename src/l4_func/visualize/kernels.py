import matplotlib.pyplot as plt
import numpy as np

from src.l4_func.utils import fft_Double_Gaussian


def plot_kernel(spatial, freq, name):
    """画单个核函数的检验图（1*4）：空域 2D、频域 2D、空域 1D 剖面、频域 1D 剖面。"""
    n_side = spatial.shape[0]
    ctr = n_side // 2
    r_1d = np.arange(0, ctr + 1)
    n_1d = r_1d / n_side

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), layout="constrained")

    im1 = axes[0].imshow(spatial)
    fig.colorbar(im1, ax=axes[0])
    axes[0].set_title(f"{name}: spatial")

    im2 = axes[1].imshow(freq)
    fig.colorbar(im2, ax=axes[1])
    axes[1].set_title(f"{name}: freq")

    axes[2].plot(r_1d, spatial[ctr, ctr:], "-o", markersize=3)
    axes[2].axhline(0, color="k", ls="--", lw=0.8)
    axes[2].set(title=f"{name}: spatial 1D", xlabel="Distance (grid)")

    freq_1d = freq[ctr, ctr:]
    n_peak = n_1d[np.argmax(freq_1d)]
    axes[3].plot(n_1d, freq_1d, "-o", markersize=3)
    axes[3].axhline(0, color="k", ls="--", lw=0.8)
    axes[3].axvline(n_peak, color="r", ls="--", lw=0.8)
    axes[3].set(title=f"{name}: freq 1D (peak={n_peak:.3f})", xlabel="Freq (cycles/grid)")

    return fig, axes


def plot_spectrum_comparison(config):
    """在物理单位 (mm^-1) 下将 C~(rho) 与 K~(rho) 叠在一起对比峰值频率。"""
    d_unit = config.l4.um_per_deg * config.l4.deg_per_grid  # um / grid
    n_fine = np.linspace(0.0, 0.5, 5000)                    # cycles / grid
    rho_mm = n_fine * (1000.0 / d_unit)                     # cycles / mm

    a_c, s_c = config.input.a_center, config.input.sigma_center
    a_s, s_s = config.input.a_surround, config.input.sigma_surround
    '''
    Original formula:
        C(r) = a_c * exp(-r² / (2 * σ_c²))
             - a_s * exp(-r² / (2 * σ_s²))

    After 2D FFT for C(r):
        F_2D{C}(f) = 2π * a_c * σ_c² * exp(-(2π * σ_c * f)² / 2)
                   - 2π * a_s * σ_s² * exp(-(2π * σ_s * f)² / 2)
    '''
    c_ft = (
        2 * np.pi * a_c * s_c**2 * np.exp(-((2 * np.pi * s_c * n_fine) ** 2) / 2)
        - 2 * np.pi * a_s * s_s**2 * np.exp(-((2 * np.pi * s_s * n_fine) ** 2) / 2)
    )

    fft_e = fft_Double_Gaussian(
        n_fine, config.recurrent.kappa.e, config.recurrent.sigma_narrow.e, config.recurrent.sigma_broad.e
    )
    fft_i = fft_Double_Gaussian(
        n_fine, config.recurrent.kappa.i, config.recurrent.sigma_narrow.i, config.recurrent.sigma_broad.i
    )
    k_ft = 1.0 / (1.0 - (config.recurrent.A.e * fft_e + config.recurrent.A.i * fft_i))

    rho_c = rho_mm[np.argmax(c_ft)]
    rho_k = rho_mm[np.argmax(k_ft)]

    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    ax.plot(rho_mm, c_ft, label=f"C(rho), peak={rho_c:.2f} mm^-1, max={c_ft.max():.2f}")
    ax.plot(rho_mm, k_ft, label=f"K(rho), peak={rho_k:.2f} mm^-1, max={k_ft.max():.2f}")
    ax.axvline(rho_c, color="C0", ls="--", lw=0.8)
    ax.axvline(rho_k, color="C1", ls="--", lw=0.8)
    ax.axhline(0, color="k", ls="--", lw=0.6)
    ax.legend()
    ax.set(title="Fourier Spectra: C(rho) vs K(rho)", xlabel="Spatial frequency rho (mm^-1)")

    return fig, ax
