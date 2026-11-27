import numpy as np

def double_Gassian(distance, a1, sigma1, a2, sigma2
):
    return a1 * np.exp(-distance**2 / (2 * sigma1**2)) - a2 * np.exp(-distance**2 / (2 * sigma2**2))

def fft_Double_Gassian(n, kappa, sigma1, sigma2):
    '''
    Original formula:
        f(x) = κ * [1 / (√(2π) * σ_1)] * exp(-x² / (2 * σ_1²))
            + (1 - κ) * [1 / (√(2π) * σ_2)] * exp(-x² / (2 * σ_2²))

    After FFT:
        G_n = κ * exp(-(2π * σ_1 * n)² / 2)
            + (1 - κ) * exp(-(2π * σ_2 * n)² / 2)
    '''
    return kappa * np.exp(-((2 * np.pi * sigma1 * n) ** 2) / 2) \
            + (1 - kappa) * np.exp(-((2 * np.pi * sigma2 * n) ** 2) / 2 )

def ctr_to_thalamocortical_projection(
    mat,
    ctr,
    n_side
):
    # move: s = i -ctr
    # position before moving: p = x - (i - ctr) = x -i +ctr (% n_side)
    # idx is mapping position before moving to position after moving
    c = np.arange(n_side)
    idx = (c[None, :] - c[:, None] + ctr) % n_side
    # result is 4 dimensions: (L4_x, L4_y, Thal_x, Thal_y)
    return mat[idx[:, None, :, None], idx[None, :, None, :]]


def l2_norm(mat, L):
    return mat * L / np.linalg.norm(mat)
