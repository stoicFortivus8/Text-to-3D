import os, json, argparse, torch, numpy as np
from PIL import Image
from tqdm import trange
from gaussian_model import GaussianScene
from splat_renderer import render_gaussians
from cameras import intrinsics, turntable

def load_dataset(path):
    with open(os.path.join(path, "cameras.json"), "r") as f:
        cams = json.load(f)
    imgs = []
    cams_rt = []
    for i, item in enumerate(cams["views"]):
        img = Image.open(os.path.join(path, item["image"])).convert("RGB")
        imgs.append(torch.from_numpy(np.asarray(img)).float()/255.0)
        R = torch.tensor(item["R"], dtype=torch.float32)
        t = torch.tensor(item["t"], dtype=torch.float32)
        cams_rt.append((R, t))
    K = torch.tensor(cams["K"], dtype=torch.float32)
    H, W = imgs[0].shape[:2]
    imgs = torch.stack([x for x in imgs], dim=0)  # (V,H,W,3)
    return imgs, cams_rt, K, H, W

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-1)
    ap.add_argument("--num_gauss", type=int, default=800)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--W", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs("outputs", exist_ok=True)
    imgs, cams_rt, K, H0, W0 = load_dataset(args.data)
    # Optionally downscale to HxW requested
    if (args.H, args.W) != (H0, W0):
        imgs = torch.nn.functional.interpolate(imgs.permute(0,3,1,2), size=(args.H, args.W), mode="bilinear", align_corners=False).permute(0,2,3,1)
        H, W = args.H, args.W
        K = K.clone()
        K[0,0] *= (W/ W0);  K[1,1] *= (H/ H0)
        K[0,2] *= (W/ W0);  K[1,2] *= (H/ H0)
    else:
        H, W = H0, W0

    scene = GaussianScene(num_gauss=args.num_gauss, device=args.device).to(args.device)
    opt = torch.optim.Adam(scene.parameters(), lr=args.lr)

    imgs = imgs.to(args.device)
    K = K.to(args.device)
    cams_rt = [(R.to(args.device), t.to(args.device)) for (R,t) in cams_rt]

    for it in trange(args.iters):
        v = np.random.randint(0, len(cams_rt))
        R, t = cams_rt[v]
        pred = render_gaussians(scene, R, t, K, H, W)
        loss = ((pred - imgs[v])**2).mean()
        # tiny regularization on scales
        loss = loss + 1e-4 * (scene.scales**2).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()
        scene.clamp_()

        if (it+1) % max(50, args.iters//6) == 0:
            with torch.no_grad():
                im = (pred.clamp(0,1)*255).byte().cpu().numpy()
            Image.fromarray(im).save(f"outputs/preview_step_{it+1:04d}.png")

    torch.save(scene.state_dict(), "outputs/ckpt.pt")
    print("Saved outputs/ckpt.pt")

if __name__ == "__main__":
    main()
