import numpy as np


def calculate_receptive_field_fourier_power(w, crop_size=None):
    """计算每个 L4 神经元感受野的 2D 傅里叶功率谱，可选裁剪中心 crop_size × crop_size。"""
    w_freq = np.fft.fft2(np.fft.ifftshift(w, axes=(-2, -1)), axes=(-2, -1))
    power = np.abs(np.fft.fftshift(w_freq, axes=(-2, -1))) ** 2

    if crop_size is not None:
        h, w_dim = power.shape[-2:]
        h0 = (h - crop_size) // 2
        w0 = (w_dim - crop_size) // 2
        power = power[..., h0 : h0 + crop_size, w0 : w0 + crop_size]
    return power
