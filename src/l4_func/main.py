from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

from src.l4_func.analysis.weights import analyze_weights
from src.l4_func.network import L4
from src.l4_func.simulation import build_kernels, run_simulation
from src.l4_func.utils import center_rf
from src.l4_func.visualize.kernels import plot_kernel, plot_spectrum_comparison
from src.l4_func.visualize.receptive_fields import (
    animate_rf,
    plot_rf_evolution,
    plot_rf_fourier_power,
    plot_rf_mosaic,
)
from src.l4_func.visualize.weights import plot_corr_vs_distance, plot_tuning_summary

ROOT = Path(__file__).resolve().parents[2]
config_path = ROOT / "src" / "l4_func" / "config.yaml"

OmegaConf.register_resolver("oc.eval", eval, replace=True, annotation_validation="off")
config = OmegaConf.load(config_path)

# 1. 创建本次实验的输出目录并备份配置
run_dir = ROOT / "runs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
fig_dir = run_dir / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)
OmegaConf.save(config, run_dir / "config.yaml")

# 2. 构建网络与核函数
l4 = L4(config.l4.n_side, config.l4.um_per_deg, config.l4.deg_per_grid)
kernels = build_kernels(l4, config)

# 3. 画核函数检验图（每个核单独一张图）
print("Plotting kernels...", flush=True)
for filename, spatial, freq, name in [
    ("kernel_C.png", kernels["c_spatial"], kernels["c_freq"], "Input Correlation C"),
    ("kernel_K0.png", kernels["k0_spatial"], kernels["k0_freq"], "Recurrent K0"),
    ("kernel_A.png", kernels["a_spatial"], kernels["a_freq"], "Arbor A"),
]:
    fig, _ = plot_kernel(spatial, freq, name)
    fig.savefig(fig_dir / filename)
    plt.close(fig)

fig, _ = plot_spectrum_comparison(config)
fig.savefig(fig_dir / "kernels_spectrum.png")
plt.close(fig)

# 4. 运行模拟并保存结果
print("Running simulation...", flush=True)
w_trace = run_simulation(l4, config, kernels)
np.savez(run_dir / "results.npz", w_trace=w_trace)

# 5. 感受野分析与画图（先将每个神经元的感受野平移居中）
print("Plotting receptive fields...", flush=True)
w_trace_ctr = center_rf(w_trace)
w_final_ctr = w_trace_ctr[..., -1]

fig, _ = plot_rf_mosaic(w_final_ctr)
fig.savefig(fig_dir / "rf_final.png", dpi=150)
plt.close(fig)

fig, _ = plot_rf_fourier_power(w_final_ctr, crop_size=11)
fig.savefig(fig_dir / "rf_fourier_power.png", dpi=150)
plt.close(fig)

fig, _ = plot_rf_evolution(w_trace_ctr, n_panels=5, step_per_record=config.train.step_per_record)
fig.savefig(fig_dir / "rf_evolution.png", dpi=150)
plt.close(fig)

fig, anim = animate_rf(w_trace_ctr, fps=8, step_per_record=config.train.step_per_record)
anim.save(fig_dir / "rf_evolution.gif", writer="pillow", fps=8)
plt.close(fig)

# 6. 权重统计与画图（光栅调谐、朝向图、gOSI、Corr(d)）
print("Analyzing and plotting tuning statistics...", flush=True)
stats = analyze_weights(w_trace_ctr, l4, config, kernels["k_resolvent_freq"])

for mode, name in [("ffwd", "Feedforward (r_ffwd^2)"), ("rec", "Recurrent (r_rec)")]:
    fig, _ = plot_tuning_summary(stats, mode, name)
    fig.savefig(fig_dir / f"tuning_{mode}.png", dpi=150)
    plt.close(fig)

    fig, _ = plot_corr_vs_distance(stats, mode, name)
    fig.savefig(fig_dir / f"corr_d_{mode}.png", dpi=150)
    plt.close(fig)

print(f"Done! Results saved to: {run_dir}", flush=True)
