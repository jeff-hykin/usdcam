"""Reference images for tests/splats.rs, rendered with gsplat's PyTorch implementation.

gsplat (github.com/nerfstudio-project/gsplat) projects and colors the splats: its own
`_quat_scale_to_covar_preci`, `_fully_fused_projection` (EWA, the 0.3 px^2 low-pass, its
Jacobian clamp) and `_spherical_harmonics`. Its pure-PyTorch rasterizer needs CUDA for the tile
intersection, so the compositing here follows its CUDA kernel instead: each splat over the pixels of
its 3.33-sigma box, alpha = min(0.999, opacity * exp(-power)), splats under 1/255 skipped, front to
back by depth, a pixel done before the splat that would leave less than 1e-4 of its light.

    uv venv -p 3.12 target/splat_ref/.venv
    uv pip install -p target/splat_ref/.venv/bin/python torch numpy pillow gsplat
    target/splat_ref/.venv/bin/python scripts/splat_reference.py

It writes tests/fixtures/splats/<view>.png for every view in tests/fixtures/splats/views.json,
from the test scene tests/splats.rs downloads (the first splats of a public 3DGS scene).
"""

import json
import math
import os
import struct
import urllib.request

import numpy as np
import torch
from PIL import Image
from gsplat.cuda import _torch_impl as gs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures", "splats")


def scene_file(views):
    """The test scene: the first `count` splats of the public .ply, fetched with a range request."""
    source = views["source"]
    path = os.path.join(ROOT, "target", "splat-data", source["name"])
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    head = urllib.request.urlopen(urllib.request.Request(source["url"], headers={"Range": "bytes=0-65535"})).read()
    end = head.index(b"end_header\n") + len(b"end_header\n")
    header = head[:end].decode()
    stride = 4 * sum(1 for line in header.splitlines() if line.startswith("property float"))
    total = end + source["count"] * stride
    body = urllib.request.urlopen(urllib.request.Request(source["url"], headers={"Range": f"bytes={end}-{total - 1}"})).read()
    lines = [f"element vertex {source['count']}" if line.startswith("element vertex") else line for line in header.splitlines()]
    with open(path, "wb") as f:
        f.write(("\n".join(lines) + "\n").encode())
        f.write(body)
    return path


def read_ply(path):
    data = open(path, "rb").read()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    names = [line.split()[-1] for line in data[:end].decode().splitlines() if line.startswith("property")]
    count = int(next(line.split()[-1] for line in data[:end].decode().splitlines() if line.startswith("element vertex")))
    table = np.frombuffer(data[end:end + count * 4 * len(names)], dtype="<f4").reshape(count, len(names))
    return {name: table[:, i] for i, name in enumerate(names)}


def render(ply, view):
    width, height = view["width"], view["height"]
    means = torch.tensor(np.stack([ply["x"], ply["y"], ply["z"]], 1), dtype=torch.float64)
    quats = torch.tensor(np.stack([ply[f"rot_{i}"] for i in range(4)], 1), dtype=torch.float64)
    quats = quats / quats.norm(dim=1, keepdim=True)
    scales = torch.exp(torch.tensor(np.stack([ply[f"scale_{i}"] for i in range(3)], 1), dtype=torch.float64))
    opacities = torch.sigmoid(torch.tensor(ply["opacity"], dtype=torch.float64))
    rest = sorted((k for k in ply if k.startswith("f_rest_")), key=lambda k: int(k.split("_")[-1]))
    per = len(rest) // 3
    dc = np.stack([ply[f"f_dc_{i}"] for i in range(3)], 1)[:, None, :]
    others = np.stack([ply[k] for k in rest], 1).reshape(-1, 3, per).transpose(0, 2, 1)
    coeffs = torch.tensor(np.concatenate([dc, others], 1), dtype=torch.float64)
    degree = int(math.sqrt(per + 1)) - 1

    eye = torch.tensor(view["eye"], dtype=torch.float64)
    optical = torch.tensor(view["optical"], dtype=torch.float64).T  # columns: x right, y down, z forward
    viewmat = torch.eye(4, dtype=torch.float64)
    viewmat[:3, :3] = optical.T
    viewmat[:3, 3] = -optical.T @ eye
    # usdcam's intrinsics are OpenCV's (a pixel's center at +0); gsplat's pixel centers are at +0.5.
    K = torch.tensor([[view["fx"], 0, view["cx"] + 0.5], [0, view["fy"], view["cy"] + 0.5], [0, 0, 1]], dtype=torch.float64)

    covars, _ = gs._quat_scale_to_covar_preci(quats, scales, compute_covar=True, compute_preci=False, triu=False)
    radii, means2d, depths, conics, _ = gs._fully_fused_projection(
        means[None], covars[None], viewmat[None, None], K[None, None], width, height, near_plane=view["near"],
        eps2d=float(os.environ.get("SPLAT_EPS2D", "0.3")),
    )
    radii, means2d, depths, conics = radii[0, 0], means2d[0, 0], depths[0, 0], conics[0, 0]
    dirs = means - eye
    colors = torch.clamp_min(gs._spherical_harmonics(degree, dirs, coeffs) + 0.5, 0.0)

    keep = (radii > 0).all(dim=-1).numpy()
    ids = np.nonzero(keep)[0]
    r = radii.numpy()[ids]
    m = means2d.numpy()[ids]
    c = conics.numpy()[ids]
    o = opacities.numpy()[ids]
    d = depths.numpy()[ids]
    col = colors.numpy()[ids]
    linear = os.environ.get("SPLAT_BLEND") == "linear"
    if linear:
        # Blended in linear light (decoded from sRGB, encoded after), as a renderer that composites in linear does.
        col = np.where(col <= 0.04045, col / 12.92, ((col + 0.055) / 1.055) ** 2.4)
    pixel_ids, splat_ids, alphas = [], [], []
    for k in range(len(ids)):
        x0, x1 = max(0, int(m[k, 0] - r[k, 0])), min(width, int(m[k, 0] + r[k, 0]) + 1)
        y0, y1 = max(0, int(m[k, 1] - r[k, 1])), min(height, int(m[k, 1] + r[k, 1]) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        dx = xs + 0.5 - m[k, 0]
        dy = ys + 0.5 - m[k, 1]
        power = 0.5 * (c[k, 0] * dx * dx + c[k, 2] * dy * dy) + c[k, 1] * dx * dy
        alpha = np.minimum(0.999, o[k] * np.exp(-power))
        ok = (power >= 0) & (alpha >= 1.0 / 255.0)
        if os.environ.get("SPLAT_CUTOFF"):
            # A quad out to `cutoff` sigmas along each axis of the ellipse (bevy_gaussian_splatting's), nothing skipped below 1/255.
            cutoff = float(os.environ["SPLAT_CUTOFF"])
            cov = np.linalg.inv(np.array([[c[k, 0], c[k, 1]], [c[k, 1], c[k, 2]]]))
            values, vectors = np.linalg.eigh(cov)
            along = np.stack([dx, dy], -1) @ vectors
            ok = (power >= 0) & (np.abs(along[..., 0]) <= cutoff * np.sqrt(values[0])) & (np.abs(along[..., 1]) <= cutoff * np.sqrt(values[1]))
        pixel_ids.append((ys * width + xs)[ok])
        splat_ids.append(np.full(ok.sum(), k))
        alphas.append(alpha[ok])
    pixel_ids = np.concatenate(pixel_ids)
    splat_ids = np.concatenate(splat_ids)
    alphas = np.concatenate(alphas)
    order = np.lexsort((d[splat_ids], pixel_ids))
    pixel_ids, splat_ids, alphas = pixel_ids[order], splat_ids[order], alphas[order]
    # Per pixel: the light left after each splat, a segmented running product.
    logs = np.log1p(-alphas)
    run = np.cumsum(logs)
    starts = np.r_[0, np.nonzero(np.diff(pixel_ids))[0] + 1]
    first = np.repeat(starts, np.diff(np.r_[starts, len(pixel_ids)]))
    before = run[first] - logs[first]
    after = np.exp(run - before)
    t_before = np.exp(run - logs - before)
    used = after > 1e-4
    weights = np.where(used, alphas * t_before, 0.0)
    image = np.zeros((height * width, 3))
    np.add.at(image, pixel_ids, weights[:, None] * col[splat_ids])
    image = np.clip(image.reshape(height, width, 3), 0, 1)
    if linear:
        image = np.where(image <= 0.0031308, 12.92 * image, 1.055 * image ** (1 / 2.4) - 0.055)
    return image


def main():
    views = json.load(open(os.path.join(FIXTURES, "views.json")))
    ply = read_ply(scene_file(views))
    for name, view in views["views"].items():
        image = render(ply, view)
        out = os.environ.get("SPLAT_OUT_PREFIX", FIXTURES + "/") + f"{name}.png"
        Image.fromarray((image * 255 + 0.5).astype(np.uint8)).save(out)
        print(out)


if __name__ == "__main__":
    main()
