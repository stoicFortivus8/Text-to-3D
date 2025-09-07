import torch, torch.nn.functional as F

def project_points(xyz, R, t, K, H, W):
    # cam coords
    xc = (R @ xyz.T) + t[:,None]
    x, y, z = xc[0], xc[1], xc[2].clamp(min=1e-4)
    u = (K[0,0]*x/z + K[0,2])
    v = (K[1,1]*y/z + K[1,2])
    return u, v, z

def render_gaussians(scene, R, t, K, H, W, beta_depth=0.05):
    # Build pixel grid (H*W,)
    device = scene.means.device
    ys, xs = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    xs = xs.reshape(-1).float()
    ys = ys.reshape(-1).float()

    # Project points
    u, v, z = project_points(scene.means, R, t, K, H, W)

    # Compute per-point Gaussian weights on the whole image (fully vectorized)
    # w_i(p) = opacity_i * exp(- ((x - u_i)^2 + (y - v_i)^2) / (2*sigma_i^2)) * depth_weight
    sigma = scene.scales.squeeze(1)  # (N,)
    N = u.shape[0]
    P = xs.shape[0]

    # (N,1) vs (1,P) broadcasting
    dx2 = (xs[None,:] - u[:,None])**2
    dy2 = (ys[None,:] - v[:,None])**2
    denom = (2.0 * (sigma[:,None]**2) + 1e-8)
    base = torch.exp(-(dx2 + dy2) / denom)  # (N,P)

    depth_w = torch.exp(-beta_depth * (z[:,None] - z.min()))  # nearer -> larger weight
    w = scene.opacities[:,None] * base * depth_w  # (N,P)

    # Normalize weights per pixel
    wsum = w.sum(dim=0, keepdim=True) + 1e-8  # (1,P)
    normw = w / wsum

    # Color blend: sum_i normw_i * color_i
    rgb = (normw[...,None] * scene.colors[:,None,:]).sum(dim=0)  # (P,3)
    rgb = rgb.reshape(H, W, 3).clamp(0,1)
    return rgb
