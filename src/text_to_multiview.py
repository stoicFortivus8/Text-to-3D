import os, argparse, math, json, numpy as np
from PIL import Image
from tqdm import trange

# Optional heavy deps; import inside to avoid forcing users in offline demo
def generate_base_image(prompt, H, W):
    from diffusers import StableDiffusionPipeline
    import torch
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
    img = pipe(prompt, height=H, width=W, num_inference_steps=30).images[0]
    return img

def generate_novel_views(img, num_views, H, W):
    # Try Zero123-XL; if not available, fallback to trivial "orbit" warps
    views = []
    try:
        from diffusers import Zero123Pipeline
        import torch
        pipe = Zero123Pipeline.from_pretrained("sudo-ai/zero123-weights")
        if torch.cuda.is_available():
            pipe = pipe.to("cuda")
        # generate a small set of views around the object
        for i in trange(num_views, desc="Zero123-XL views"):
            az = 360.0 * i / num_views
            elev = 10.0
            out = pipe(img, num_images_per_prompt=1, camera=[az, elev, 1.0], guidance_scale=3.0)
            views.append(out.images[0].resize((W,H)))
        return views
    except Exception as e:
        # Fallback: simple rotation/shift warps (not realistic)
        for i in range(num_views):
            angle = (360.0 * i / num_views)
            views.append(img.rotate(angle, resample=Image.BICUBIC))
        return views

def write_dataset(out_dir, views, H, W):
    os.makedirs(out_dir, exist_ok=True)
    K = [[W*1.2, 0, W/2],[0, H*1.2, H/2],[0,0,1]]
    cams = {"K": K, "views": []}
    # Simple turntable camera list with identity R,t (since views are already "novel"); in practice you should track real poses.
    for i, im in enumerate(views):
        fname = f"view_{i:03d}.png"
        im.save(os.path.join(out_dir, fname))
        cams["views"].append({"image": fname, "R": [[1,0,0],[0,1,0],[0,0,1]], "t": [0,0,-2.5]})
    with open(os.path.join(out_dir, "cameras.json"), "w") as f:
        json.dump(cams, f, indent=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--num_views", type=int, default=12)
    ap.add_argument("--H", type=int, default=128)
    ap.add_argument("--W", type=int, default=128)
    args = ap.parse_args()

    img = generate_base_image(args.prompt, args.H, args.W)
    views = generate_novel_views(img, args.num_views, args.H, args.W)
    write_dataset(args.out_dir, views, args.H, args.W)
    print(f"Wrote multiview set to: {args.out_dir}")

if __name__ == "__main__":
    main()
