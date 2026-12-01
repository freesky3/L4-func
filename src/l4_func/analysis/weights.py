import numpy as np

from src.l4_func.utils import bin_mean_sem, ctr_to_thalamocortical_projection, fit_gaussian

# 前几个网格距离稀疏，手动输入，后面变密，等距划分
DEFAULT_D_BINS = np.concatenate(
    [[1.0, np.sqrt(2.0), 2.0, np.sqrt(5.0), np.sqrt(8.0)], np.arange(3.5, 10.5, 0.5)]
)


def optimal_input_freq(config):
    """输入相关核 DoG 频谱的解析峰值频率 rho_C^0（单位：cycles/grid）。

    2D Spectrum:
        C~(ρ) = 2π * a_c * σ_c² * exp(-2π² * σ_c² * ρ²)
              - 2π * a_s * σ_s² * exp(-2π² * σ_s² * ρ²)

    Derivative = 0:
        -4π³ * a_c * σ_c⁴ * ρ * exp(-2π² * σ_c² * ρ²)
        + 4π³ * a_s * σ_s⁴ * ρ * exp(-2π² * σ_s² * ρ²) = 0

    Peak spatial frequency:
        ρ_C⁰ = √[ ln((a_c * σ_c⁴) / (a_s * σ_s⁴)) / (2π² * (σ_c² - σ_s²)) ]
    """
    a_c, s_c = config.input.a_center, config.input.sigma_center
    a_s, s_s = config.input.a_surround, config.input.sigma_surround
    return float(np.sqrt(np.log((a_c * s_c**4) / (a_s * s_s**4)) / (2 * np.pi**2 * (s_c**2 - s_s**2))))


def compute_grating_response(w_ctr, k_resolvent_freq, rho_c, dtheta_deg=15, dphi_deg=15):
    """对单帧居中权重 w_ctr (n, n, n, n) 计算前馈平方响应 r_ffwd 与循环响应 r_rec，形状 (n, n, n_theta)。"""
    n = w_ctr.shape[0]
    x = np.arange(-(n // 2), n // 2 + 1, dtype=float)
    x_grid, y_grid = np.meshgrid(x, x)

    # Drifting grating 朝向
    theta_deg = np.arange(dtheta_deg, 180 + 1, dtheta_deg, dtype=float)
    theta = np.deg2rad(theta_deg)
    # 空间相位
    phi = np.deg2rad(np.arange(dphi_deg, 360 + 1, dphi_deg, dtype=float))

    # 生成所有朝向×相位的正弦光栅，形状 (n_theta, n_phi, n, n)
    # 2D Sinusoidal Grating:
    #   G(θ, φ, x, y) = cos(2π * ρ_C⁰ * (x * cos(θ) + y * sin(θ)) + φ)
    # shape: (n_theta, n_phi, n, n)
    proj = x_grid[None, :, :] * np.cos(theta)[:, None, None] + y_grid[None, :, :] * np.sin(theta)[:, None, None]
    grating = np.cos(2 * np.pi * rho_c * proj[:, None, :, :] + phi[None, :, None, None])

    # 线性响应 → ReLU 平方 → 相位取最大得 r_ffwd；经 K 卷积再取最大得 r_rec
    r_lin = (w_ctr.reshape(n * n, n * n) @ grating.reshape(-1, n * n).T).reshape(n, n, len(theta), len(phi))
    r_pos_sqr = np.maximum(r_lin, 0.0) ** 2
    r_ffwd = r_pos_sqr.max(axis=-1) # shape: (n, n, n_theta)

    r_rec_all = np.real(
        np.fft.ifft2(np.fft.fft2(r_pos_sqr, axes=(0, 1)) * k_resolvent_freq[:, :, None, None], axes=(0, 1))
    )
    r_rec = r_rec_all.max(axis=-1) # shape: (n, n, n_theta)
    return theta_deg, r_ffwd, r_rec


def compute_orientation_tuning(r, theta_deg):
    """由调谐响应 r (n, n, n_theta) 计算偏好朝向 theta_pref (rad, [0, pi)) 与选择性 gOSI ([0, 1])。"""
    theta = np.deg2rad(theta_deg)
    z = np.sum(r * np.exp(2j * theta), axis=-1)
    theta_pref = 0.5 * (np.angle(z) % (2 * np.pi))
    gosi = np.abs(z) / np.sum(r, axis=-1)
    return theta_pref, gosi


def compute_corr_vs_distance(r, dist_mat, d_bin_centers=DEFAULT_D_BINS, skip_bins=(4, 5, 6)):
    """计算神经元对调谐曲线相关系数随皮层距离的衰减曲线及高斯拟合参数。"""
    n_neurons = dist_mat.shape[0]
    corr_mat = np.corrcoef(r.reshape(n_neurons, -1))
    iu, ju = np.triu_indices(n_neurons, k=1)

    avg, se = bin_mean_sem(corr_mat[iu, ju], dist_mat[iu, ju], d_bin_centers)
    fit_idx = np.delete(np.arange(len(d_bin_centers)), list(skip_bins))
    fit_par, fit_err = fit_gaussian(d_bin_centers[fit_idx], avg[fit_idx], se[fit_idx])
    return avg, se, fit_par, fit_err


def analyze_weights(w_trace_ctr, l4, config, k_resolvent_freq, select_steps=(1000, 2000, 4000, 8000)):
    """对选定训练步数计算前馈与循环的调谐曲线、朝向图、gOSI 和 Corr(d)。"""
    all_steps = np.arange(w_trace_ctr.shape[-1]) * config.train.step_per_record
    selected = [int(s) for s in select_steps if s in all_steps] or [int(all_steps[-1])]
    indices = [int(np.where(all_steps == s)[0][0]) for s in selected]

    rho_c = optimal_input_freq(config)
    n = l4.n_side
    dist_mat = ctr_to_thalamocortical_projection(l4.d_ctr, l4.ctr_idx, n).reshape(n * n, n * n)
    d_unit = config.l4.um_per_deg * config.l4.deg_per_grid  # um / grid

    results = {"ffwd": [], "rec": []}
    for step, idx in zip(selected, indices):
        theta_deg, r_ffwd, r_rec = compute_grating_response(w_trace_ctr[..., idx], k_resolvent_freq, rho_c)
        for mode, rsp in [("ffwd", r_ffwd), ("rec", r_rec)]:
            theta_pref, gosi = compute_orientation_tuning(rsp, theta_deg)
            avg, se, fit_par, fit_err = compute_corr_vs_distance(rsp, dist_mat)
            results[mode].append(
                {
                    "step": step,
                    "response": rsp,
                    "theta_pref": theta_pref,
                    "gosi": gosi,
                    "corr_avg": avg,
                    "corr_se": se,
                    "fit_par": fit_par,
                    "fit_err": fit_err,
                }
            )

    return {
        "theta_deg": theta_deg,
        "rho_c": rho_c,
        "d_bin_um": DEFAULT_D_BINS * d_unit,
        "d_unit": d_unit,
        "ffwd": results["ffwd"],
        "rec": results["rec"],
    }
