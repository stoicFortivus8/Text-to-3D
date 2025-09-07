import math, torch

def look_at(eye, target=(0.0,0.0,0.0), up=(0.0,1.0,0.0)):
    eye = torch.tensor(eye, dtype=torch.float32)
    target = torch.tensor(target, dtype=torch.float32)
    up = torch.tensor(up, dtype=torch.float32)
    z = (eye - target)
    z = z / (z.norm() + 1e-9)
    x = torch.cross(up, z)
    x = x / (x.norm() + 1e-9)
    y = torch.cross(z, x)
    R = torch.stack([x, y, z], dim=0)  # world->cam
    t = -R @ eye
    return R, t

def intrinsics(fx, fy, cx, cy):
    K = torch.tensor([[fx, 0, cx],
                      [0, fy, cy],
                      [0,  0,  1]], dtype=torch.float32)
    return K

def turntable(num, radius=2.5, elev_deg=15.0):
    cams = []
    for i in range(num):
        az = 360.0 * i / num
        azr = math.radians(az)
        elr = math.radians(elev_deg)
        eye = (radius*math.cos(azr)*math.cos(elr),
               radius*math.sin(elr),
               radius*math.sin(azr)*math.cos(elr))
        R, t = look_at(eye)
        cams.append((R, t))
    return cams
