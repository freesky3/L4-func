import numpy as np

def calculate_receptive_field_fourier_power(
    w_thalamocortical_projection: np.ndarray,
    crop_size = None
):
    w_freq = np.fft.fft2(w_thalamocortical_projection, axes=(-2, -1))
    power = np.abs(np.fft.fftshift(fourier, axes=(-2, -1))) ** 2

    if crop_size is not None:
        x, y = power.shape[-2:]
        x0 = (x - crop_size) // 2
        y0 = (y - crop_size) // 2
        power = power[..., y0:y0 + crop_size, x0:x0 + crop_size]
    return power
