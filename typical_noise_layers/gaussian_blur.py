import kornia.filters as g
import torch.nn as nn


class GaussianBlur(nn.Module):
    def __init__(self, kernel_size=7, sigma=2.0):
        super().__init__()
        self.sigma = sigma
        self.kernel_size = kernel_size

    def forward(self, x):
        n_a_c = [x[0].clone(), x[1].clone()]
        noised_image = n_a_c[0]
        return [g.GaussianBlur2d(
            (self.kernel_size, self.kernel_size), (self.sigma, self.sigma)
        )(noised_image), 0]
