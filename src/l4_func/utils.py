import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import t as student_t

def double_Gaussian(distance, a_center, sigma_center, a_surround, sigma_surround
):
    return a_center * np.exp(-distance**2 / (2 * sigma_center**2)) - a_surround * np.exp(-distance**2 / (2 * sigma_surround**2))

def fft_Double_Gaussian(n, kappa, sigma_narrow, sigma_broad):
    '''
    Original formula:
        f(x) = κ * [1 / (√(2π) * σ_1)] * exp(-x² / (2 * σ_1²))
            + (1 - κ) * [1 / (√(2π) * σ_2)] * exp(-x² / (2 * σ_2²))

    After FFT:
        G_n = κ * exp(-(2π * σ_1 * n)² / 2)
            + (1 - κ) * exp(-(2π * σ_2 * n)² / 2)
    '''
    return kappa * np.exp(-((2 * np.pi * sigma_narrow * n) ** 2) / 2) \
            + (1 - kappa) * np.exp(-((2 * np.pi * sigma_broad * n) ** 2) / 2 )

def ctr_to_thalamocortical_projection(
    mat,
    ctr,
    n_side
):
    # i is L4 neuron's position, which is ctr before moving
    # move: s = i -ctr
    # for a position of neuron before moving, p: after moving x = (p + (i - ctr)) % n_side
    # So, position before moving: p = x - (i - ctr) = (x -i +ctr) % n_side
    # idx is mapping position before moving to position after moving
    c = np.arange(n_side)
    # idx[i, x] means that: when the L4 center is at i, position after moving is x, position before moving is idx[i, x]
    idx = (c[None, :] - c[:, None] + ctr) % n_side
    # result is 4 dimensions: (L4_x, L4_y, Thal_x, Thal_y)
    return mat[idx[:, None, :, None], idx[None, :, None, :]]


def l2_norm(mat, L):
    return mat * L / np.linalg.norm(mat)


def center_rf(w):
    """把 4D/5D 权重 (L4_x, L4_y, Thal_x, Thal_y, ...) 中每个神经元的感受野平移对齐到中心。"""
    n_side = w.shape[0]
    ctr = n_side // 2
    c = np.arange(n_side)
    idx = (c[None, :] + c[:, None] - ctr) % n_side
    return w[c[:, None, None, None], c[None, :, None, None], idx[:, None, :, None], idx[None, :, None, :]]


def bin_mean_sem(values, coords, bin_centers):
    """按 bin_centers 构造中点边界，对落入每个箱的 values 求均值与标准误 (SEM)。"""
    c = np.asarray(bin_centers, dtype=float)
    edges = np.concatenate([[c[0] - (c[1] - c[0]) / 2], 0.5 * (c[:-1] + c[1:]), [c[-1] + (c[-1] - c[-2]) / 2]])

    valid = (coords >= edges[0]) & (coords < edges[-1])
    vals, pos = values[valid], coords[valid]
    # np.digitize is 1-based
    bin_id = np.digitize(pos, edges, right=False) - 1

    mean = np.zeros(len(c))
    sem = np.zeros(len(c))
    for b in range(len(c)):
        v = vals[bin_id == b]
        if v.size > 0:
            mean[b] = np.mean(v)
            sem[b] = np.std(v, ddof=1) / np.sqrt(v.size) if v.size > 1 else np.nan
    return mean, sem


def fit_gaussian(x, y, y_err=None):
    """拟合 A * exp(-x^2 / (2 * sigma^2)) + b，返回 (params, err_95ci)。"""
    def model(d, amp, sigma, offset):
        return amp * np.exp(-(d**2) / (2 * sigma**2)) + offset

    popt, pcov = curve_fit(
        model,
        x,
        y,
        p0=[1.0, 10.0, 0.0],
        sigma=y_err,
        bounds=([1e-5, 1e-5, 0.0], [1000.0, 1000.0, 1000.0]),
    )
    df = len(x) - len(popt)
    err_95ci = student_t.ppf(0.975, df) * np.sqrt(np.diag(pcov))
    return popt, err_95ci
