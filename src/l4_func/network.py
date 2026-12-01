import numpy as np

class L4:
    def __init__(self, n_side, um_per_deg, deg_per_grid) -> None:
        self.n_side = n_side
        assert(self.n_side % 2 == 1)
        self.um_per_deg = um_per_deg
        self.deg_per_grid = deg_per_grid

        x = np.arange(-(self.n_side // 2), self.n_side // 2 + 1, dtype=float)
        x_grid, y_grid = np.meshgrid(x, x)
        self.d_ctr = np.sqrt(x_grid**2 + y_grid**2)
        self.ctr_idx = n_side // 2
