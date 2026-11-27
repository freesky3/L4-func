import numpy as np
from scipy.optimize import curve_fit

def calculate_weight_statistics(
    w_trace: np.ndarray, # (L4_x, L4_y, Thal_x, Thal_y, n_time)
    steps: np.ndarray,
    k_resolvent_freq: np.ndarray,
):
    n_side, _, _, _, n_time = w_trace.shape
