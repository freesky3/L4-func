from pathlib import Path
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
config_path = ROOT / "src" / "l4_func" / "config.yaml"

OmegaConf.register_resolver("oc.eval", eval, replace=True, annotation_validation="off")
config = OmegaConf.load(config_path)

import numpy as np
from src.l4_func.network import L4
from src.l4_func.utils import double_Gassian, fft_Double_Gassian, ctr_to_thalamocortical_projection, l2_norm

l4 = L4(
    config.l4.n_side,
    config.l4.um_per_deg,
    config.l4.deg_per_grid
)


input_corr_ctr_spatial = double_Gassian(
    distance= l4.d_ctr,
    a1= config.input.a1,
    sigma1= config.input.sigma1,
    a2= config.input.a2,
    sigma2= config.input.sigma2
)

input_corr_ctr_freq = np.real(np.fft.fft2(np.fft.ifftshift(input_corr_ctr_spatial)))


fft_e = fft_Double_Gassian(
    n = l4.d_ctr / l4.n_side,
    kappa=config.recurrent.kappa.e,
    sigma1 = config.recurrent.sigma1.e,
    sigma2 = config.recurrent.sigma2.e
)
fft_i = fft_Double_Gassian(
    n = l4.d_ctr / l4.n_side,
    kappa=config.recurrent.kappa.i,
    sigma1= config.recurrent.sigma1.i,
    sigma2= config.recurrent.sigma2.i
)
w_rec_freq = config.recurrent.A.e * fft_e + config.recurrent.A.i * fft_i
k_resolvent_freq = np.fft.ifftshift(1 / (1 - w_rec_freq))


kc_freq = k_resolvent_freq[:, :, None, None] * input_corr_ctr_freq[None, None, :, :]

d_thalamocortical_projection = ctr_to_thalamocortical_projection(
    mat = l4.d_ctr,
    ctr = l4.ctr_idx,
    n_side=l4.n_side
)

arbor_sigma_grid = config.arbor_sigma / config.l4.deg_per_grid
arbor_thalamocortical_projection = np.exp(-(d_thalamocortical_projection ** 2) / (2 * arbor_sigma_grid ** 2))

# w is 4 dimensions: (L4_x, L4_y, Thal_x, Thal_y)
w_random = (np.random.rand(l4.n_side, l4.n_side, l4.n_side, l4.n_side) - 0.5) * 2.0
w_thalamocortical_projection = arbor_thalamocortical_projection * w_random
w_thalamocortical_projection = l2_norm(w_thalamocortical_projection, config.train.target_l2_norm)

w_trace = np.full((l4.n_side, l4.n_side, l4.n_side, l4.n_side, config.train.steps // config.train.step_per_record + 1), np.nan)
w_trace[:, :, :, :, 0] = w_thalamocortical_projection

for t in range(config.train.steps):
    w_thalamocortical_projection_freq = np.fft.fftn(w_thalamocortical_projection)
    k_conv_w_conv_c = w_thalamocortical_projection_freq * kc_freq
    dw = config.train.learning_rate * arbor_thalamocortical_projection * np.real(np.fft.ifftn(k_conv_w_conv_c))
    w_thalamocortical_projection = l2_norm(
        w_thalamocortical_projection + dw,
        config.train.target_l2_norm
    )

    if (t+1) % config.train.step_per_record == 0:
        w_trace[:, :, :, :, (t+1) // config.train.step_per_record] = w_thalamocortical_projection
