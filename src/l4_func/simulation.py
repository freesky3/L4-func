import time

import numpy as np
from scipy.fft import irfftn, rfftn

from src.l4_func.utils import (
    ctr_to_thalamocortical_projection,
    double_Gaussian,
    fft_Double_Gaussian,
    l2_norm,
)


def build_kernels(l4, config):
    """计算 C、K0、A 三个核（供画图检查），以及模拟所需的频域核 kc_freq 与 4D arbor。"""
    # 1. 输入相关核 C
    c_spatial = double_Gaussian(
        distance=l4.d_ctr,
        a_center=config.input.a_center,
        sigma_center=config.input.sigma_center,
        a_surround=config.input.a_surround,
        sigma_surround=config.input.sigma_surround,
    )
    c_freq_unshifted = np.real(np.fft.fft2(np.fft.ifftshift(c_spatial)))
    c_freq = np.fft.fftshift(c_freq_unshifted)

    # 2. L4 循环连接核 K0 与解析解算子 K = 1 / (1 - W_rec)
    n_grid = l4.d_ctr / l4.n_side
    fft_e = fft_Double_Gaussian(
        n=n_grid,
        kappa=config.recurrent.kappa.e,
        sigma_narrow=config.recurrent.sigma_narrow.e,
        sigma_broad=config.recurrent.sigma_broad.e,
    )
    fft_i = fft_Double_Gaussian(
        n=n_grid,
        kappa=config.recurrent.kappa.i,
        sigma_narrow=config.recurrent.sigma_narrow.i,
        sigma_broad=config.recurrent.sigma_broad.i,
    )
    w_rec_freq = config.recurrent.A.e * fft_e + config.recurrent.A.i * fft_i
    k_resolvent_freq = np.fft.ifftshift(1.0 / (1.0 - w_rec_freq))
    k0_freq = w_rec_freq / (1.0 - w_rec_freq)
    k0_spatial = np.real(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k0_freq))))

    # 3. 树突包络 A（先算中心 2D，再展开成 4D 投射矩阵）
    arbor_sigma_grid = config.recurrent.arbor_sigma_degree / config.l4.deg_per_grid
    a_spatial = np.exp(-(l4.d_ctr**2) / (2 * arbor_sigma_grid**2))
    a_freq = np.fft.fftshift(np.real(np.fft.fft2(np.fft.ifftshift(a_spatial))))
    arbor_4d = ctr_to_thalamocortical_projection(a_spatial, l4.ctr_idx, l4.n_side)

    kc_freq = k_resolvent_freq[:, :, None, None] * c_freq_unshifted[None, None, :, :]

    return {
        "c_spatial": c_spatial,
        "c_freq": c_freq,
        "k0_spatial": k0_spatial,
        "k0_freq": k0_freq,
        "a_spatial": a_spatial,
        "a_freq": a_freq,
        "k_resolvent_freq": k_resolvent_freq,
        "kc_freq": kc_freq,
        "arbor_4d": arbor_4d,
    }


def run_simulation(l4, config, kernels):
    """运行 Hebbian 学习动力学，返回权重演化记录 w_trace (L4_x, L4_y, Thal_x, Thal_y, n_record)。"""
    n = l4.n_side
    arbor = kernels["arbor_4d"]
    kc_rfft = kernels["kc_freq"][..., : n // 2 + 1]

    w_random = (np.random.rand(n, n, n, n) - 0.5) * 2.0
    w = l2_norm(arbor * w_random, config.train.target_l2_norm)

    n_record = config.train.steps // config.train.step_per_record + 1
    w_trace = np.full((n, n, n, n, n_record), np.nan)
    w_trace[..., 0] = w

    t0 = time.perf_counter()
    for t in range(config.train.steps):
        k_conv_w_conv_c = rfftn(w) * kc_rfft
        dw = config.train.learning_rate * arbor * irfftn(k_conv_w_conv_c, s=w.shape)
        w = l2_norm(w + dw, config.train.target_l2_norm)

        if (t + 1) % config.train.step_per_record == 0:
            w_trace[..., (t + 1) // config.train.step_per_record] = w
            elapsed = time.perf_counter() - t0
            print(f"Step {t + 1:5d} / {config.train.steps} ({elapsed:.1f}s)", flush=True)

    return w_trace
