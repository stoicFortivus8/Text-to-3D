import os, argparse, torch, numpy as np
from PIL import Image
import trimesh
from gaussian_model import GaussianScene
from splat_renderer import render_gaussians
from cameras import intrinsics, turntable

def save_ply(means, colors, path):
    # Save as point cloud PLY (ignoring scales/opacities for simplicity)
    vertices = means.cpu().numpy()
    colors = (colors.clamp(0,1).cpu().numpy()*255).astype(np.uint8)
    # trimesh point cloud
    cloud = trimesh.PointCloud(vertices, colors=colors)
    cloud.export(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--W", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    scene = GaussianScene(num_gauss=1, device=args.device)  # dummy init
    state = torch.load(args.checkpoint, map_location=args.device)
    scene.load_state_dict(state)

    # Random turntable preview
    K = torch.tensor([[args.W*1.2, 0, args.W/2],
                      [0, args.H*1.2, args.H/2],
                      [0, 0, 1]], dtype=torch.float32, device=args.device)
    cams = turntable(6, radius=3.0, elev_deg=15.0)
    for i,(R,t) in enumerate(cams):
        R, t = R.to(args.device), t.to(args.device)
        img = render_gaussians(scene, R, t, K, args.H, args.W)
        im = (img.clamp(0,1)*255).byte().cpu().numpy()
        Image.fromarray(im).save(f"outputs/preview_{i:02d}.png")

    save_ply(scene.means, scene.colors, "outputs/scene.ply")
    print("Wrote outputs/preview_*.png and outputs/scene.ply")

if __name__ == "__main__":
    main()
