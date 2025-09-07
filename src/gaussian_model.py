import torch, math

class GaussianScene(torch.nn.Module):
    def __init__(self, num_gauss=1000, init_scale=0.1, device="cpu"):
        super().__init__()
        self.means = torch.nn.Parameter(torch.randn(num_gauss, 3, device=device) * 0.5)
        self.scales = torch.nn.Parameter(torch.ones(num_gauss, 1, device=device) * init_scale)
        self.opacities = torch.nn.Parameter(torch.full((num_gauss,1), 0.5, device=device))
        self.colors = torch.nn.Parameter(torch.rand(num_gauss, 3, device=device))

    def clamp_(self):
        with torch.no_grad():
            self.scales.clamp_(1e-3, 0.5)
            self.opacities.clamp_(0.0, 1.0)
            self.colors.clamp_(0.0, 1.0)
