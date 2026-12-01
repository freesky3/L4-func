import matplotlib.pyplot as plt
import numpy as np


def plot_tuning_summary(stats, mode, name, n_curves=50):
    """对比早期与终态（2×4）：调谐曲线簇、HSV 朝向图(gOSI 为透明度)、朝向直方图、gOSI 直方图。"""
    records = stats[mode]
    pair = [records[0], records[-1]]
    theta_ext = np.concatenate([[0.0], stats["theta_deg"]])

    rng = np.random.default_rng(0)
    n_neurons = pair[0]["response"].shape[0] ** 2
    sample_idx = np.sort(rng.choice(n_neurons, size=min(n_curves, n_neurons), replace=False))

    fig, axes = plt.subplots(2, 4, figsize=(16, 7), layout="constrained")
    for row, rec in enumerate(pair):
        step = rec["step"]
        rsp_flat = rec["response"].reshape(n_neurons, -1)

        # 1. 随机抽样 50 条调谐曲线
        for k in sample_idx:
            y = rsp_flat[k]
            axes[row, 0].plot(theta_ext, np.concatenate([[y[-1]], y]), lw=0.8, alpha=0.7)
        axes[row, 0].set(title=f"{name}: Tuning curves (Step {step})", xlabel="Orientation (deg)", xlim=(0, 180))

        # 2. 2D 偏好朝向图（gOSI 控制透明度；循环响应有轻微负值时 gOSI 可能略超 1，需 clip 到 [0, 1]）
        im = axes[row, 1].imshow(
            rec["theta_pref"], cmap="hsv", vmin=0, vmax=np.pi, alpha=np.clip(rec["gosi"], 0.0, 1.0)
        )
        cb = fig.colorbar(im, ax=axes[row, 1], ticks=np.linspace(0, np.pi, 5))
        cb.set_ticklabels(["0°", "45°", "90°", "135°", "180°"])
        axes[row, 1].set_title(f"Orientation map (Step {step})")

        # 3. 偏好朝向分布
        axes[row, 2].hist(np.rad2deg(rec["theta_pref"]).ravel(), bins=np.arange(0, 181, 15))
        axes[row, 2].set(title="Pref. orientation", xlabel="deg", xlim=(0, 180))

        # 4. gOSI 分布
        axes[row, 3].hist(rec["gosi"].ravel(), bins=np.linspace(0, 1, 21))
        axes[row, 3].set(title="gOSI", xlim=(0, 1))

    return fig, axes


def plot_corr_vs_distance(stats, mode, name):
    """画多时间步的调谐相关性 Corr(d) 误差棒曲线及高斯拟合长度 lambda (um)。"""
    d_um = stats["d_bin_um"]
    d_unit = stats["d_unit"]
    d_fit = np.linspace(0, 100, 200)

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for rec in stats[mode]:
        avg, se = rec["corr_avg"], rec["corr_se"]
        par, err = rec["fit_par"].copy(), rec["fit_err"].copy()
        par[1] *= d_unit
        err[1] *= d_unit

        if avg[0] >= 0.15:
            label = f"Step {rec['step']}: λ = {par[1]:.2f} ± {err[1]:.2f} μm"
            line = ax.errorbar(d_um, avg, yerr=se, fmt="-o", markersize=3, label=label)
            ax.plot(
                d_fit,
                par[0] * np.exp(-(d_fit**2) / (2 * par[1] ** 2)) + par[2],
                "--",
                color=line[0].get_color(),
                lw=1,
            )
        else:
            ax.errorbar(d_um, avg, yerr=se, fmt="-o", markersize=3, label=f"Step {rec['step']}")

    ax.axhline(0, color="k", ls="--", lw=0.8)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set(
        title=f"{name}: Tuning correlation Corr(d)",
        xlabel=f"Cortical distance (μm) ({d_unit:.0f} μm/grid)",
        ylabel="Correlation",
        xlim=(0, 100),
        ylim=(-0.1, 0.8),
    )
    return fig, ax
