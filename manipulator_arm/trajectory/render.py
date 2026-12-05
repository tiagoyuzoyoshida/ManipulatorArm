"""Simple z-buffer renderer for the trajectory GIF.

Matplotlib 3D sorts whole triangles by depth, so long thin parts (rods, tubes) get
drawn over parts that should hide them. Depth is tested per pixel here instead.
"""

import numpy as np
from PIL import Image

BG_RGB = np.array([0xF2, 0xF4, 0xF8], dtype=float) / 255.0
GRID_RGB = np.array([0xD5, 0xDB, 0xE3], dtype=float) / 255.0
EDGE_RGB = np.array([0.12, 0.15, 0.18])

_LIGHT_KEY = np.array([0.55, -0.60, 0.58]) / np.linalg.norm([0.55, -0.60, 0.58])
_LIGHT_FILL = np.array([-0.60, 0.40, 0.69]) / np.linalg.norm([-0.60, 0.40, 0.69])


class Camera:
    """Perspective camera looking at `target` from spherical angles (degrees), like matplotlib's view_init."""

    def __init__(self, target, elev_deg, azim_deg, distance, fov_deg, width, height):
        e, a = np.deg2rad(elev_deg), np.deg2rad(azim_deg)
        self.target = np.asarray(target, dtype=float)
        self.eye = self.target + distance * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        fwd = self.target - self.eye
        self.fwd = fwd / np.linalg.norm(fwd)
        right = np.cross(self.fwd, [0.0, 0.0, 1.0])
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.fwd)
        self.width, self.height = width, height
        self.focal = 0.5 * width / np.tan(np.deg2rad(fov_deg) / 2.0)

    def project(self, pts):
        """World points (..., 3) -> screen x, screen y, depth."""
        rel = pts - self.eye
        x = rel @ self.right
        y = rel @ self.up
        z = rel @ self.fwd
        return self.width / 2.0 + self.focal * x / z, self.height / 2.0 - self.focal * y / z, z


class Scene:
    def __init__(self):
        self.meshes = []  # (world triangles (n,3,3), rgb)
        self.lines = []  # (world points (m,3), rgb, alpha per point (m,), radius_px, depth_bias_m)

    def add_mesh(self, verts, faces, tf, rgba):
        v = np.asarray(verts, dtype=float) @ tf[:3, :3].T + tf[:3, 3]
        self.meshes.append((v[np.asarray(faces)], np.asarray(rgba[:3], dtype=float)))

    def add_polyline(self, pts, rgb, radius_px, alphas=None, step_m=0.002, depth_bias_m=0.01):
        """Depth-tested polyline; `alphas` (one per input point) fades it along its length."""
        pts = np.asarray(pts, dtype=float)
        alphas = np.ones(len(pts)) if alphas is None else np.asarray(alphas, dtype=float)
        dense, dense_a = [pts[:1]], [alphas[:1]]
        for k, (p0, p1) in enumerate(zip(pts[:-1], pts[1:])):
            n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step_m)))
            f = np.arange(1, n + 1) / n
            dense.append(p0 + (p1 - p0) * f[:, None])
            dense_a.append(alphas[k] + (alphas[k + 1] - alphas[k]) * f)
        self.lines.append((np.vstack(dense), np.asarray(rgb, dtype=float), np.concatenate(dense_a), radius_px, depth_bias_m))

    def add_floor_grid(self, values, rgb=GRID_RGB, radius_px=1.0):
        lo, hi = values[0], values[-1]
        for c in values:
            self.add_polyline([[c, lo, 0.0], [c, hi, 0.0]], rgb, radius_px, depth_bias_m=0.004)
            self.add_polyline([[lo, c, 0.0], [hi, c, 0.0]], rgb, radius_px, depth_bias_m=0.004)


def _rasterize(cam, tris_world, face_rgb, face_normal, face_obj):
    W, H = cam.width, cam.height
    zbuf = np.full((H, W), np.inf)
    rgb = np.tile(BG_RGB, (H, W, 1))
    nbuf = np.zeros((H, W, 3))
    obuf = np.full((H, W), -1, dtype=np.int64)

    sx, sy, sz = cam.project(tris_world)
    area = (sx[:, 1] - sx[:, 0]) * (sy[:, 2] - sy[:, 0]) - (sx[:, 2] - sx[:, 0]) * (sy[:, 1] - sy[:, 0])
    # Back-face culling (meshes are closed with outward normals)
    facing = np.einsum("ij,ij->i", face_normal, tris_world.mean(axis=1) - cam.eye) < 0.0
    keep = facing & (np.abs(area) > 1e-9) & np.all(sz > 1e-3, axis=1)
    x0 = np.clip(np.floor(sx.min(1)), 0, W - 1).astype(int)
    x1 = np.clip(np.ceil(sx.max(1)), 0, W - 1).astype(int)
    y0 = np.clip(np.floor(sy.min(1)), 0, H - 1).astype(int)
    y1 = np.clip(np.ceil(sy.max(1)), 0, H - 1).astype(int)
    keep &= (x1 >= x0) & (y1 >= y0) & (sx.max(1) >= 0) & (sx.min(1) < W) & (sy.max(1) >= 0) & (sy.min(1) < H)

    for i in np.flatnonzero(keep):
        ax_, bx, cx = sx[i]
        ay, by, cy = sy[i]
        xs = np.arange(x0[i], x1[i] + 1) + 0.5
        ys = np.arange(y0[i], y1[i] + 1) + 0.5
        px, py = np.meshgrid(xs, ys)
        inv = 1.0 / area[i]
        w0 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) * inv
        w1 = ((cx - px) * (ay - py) - (ax_ - px) * (cy - py)) * inv
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        # Perspective-correct depth
        z = 1.0 / (w0 / sz[i, 0] + w1 / sz[i, 1] + w2 / sz[i, 2])
        sl = (slice(y0[i], y1[i] + 1), slice(x0[i], x1[i] + 1))
        win = inside & (z < zbuf[sl])
        if not win.any():
            continue
        zbuf[sl][win] = z[win]
        rgb[sl][win] = face_rgb[i]
        nbuf[sl][win] = face_normal[i]
        obuf[sl][win] = face_obj[i]
    return zbuf, rgb, nbuf, obuf


def _edges(zbuf, nbuf, obuf):
    """CAD-style outline: object boundaries, silhouettes (depth jumps) and sharp creases."""
    edge = np.zeros(zbuf.shape, dtype=float)
    finite = np.isfinite(zbuf)
    zf = np.where(finite, zbuf, 1e3)
    for dy, dx in ((0, 1), (1, 0)):
        a = (slice(0, zbuf.shape[0] - dy), slice(0, zbuf.shape[1] - dx))
        b = (slice(dy, None), slice(dx, None))
        diff_obj = obuf[a] != obuf[b]
        dz = np.abs(zf[a] - zf[b]) > 0.012 * np.minimum(zf[a], zf[b])
        crease = (np.sum(nbuf[a] * nbuf[b], axis=-1) < np.cos(np.deg2rad(35.0))) & finite[a] & finite[b]
        e = (diff_obj & (finite[a] | finite[b])) | (dz & (finite[a] | finite[b]))
        strength = np.where(e, 0.55, np.where(crease, 0.22, 0.0))
        edge[a] = np.maximum(edge[a], strength)
    return edge


def render(scene, cam, supersample=2):
    """Render `scene` with `cam`; returns a PIL image at the camera's size divided by `supersample`."""
    tris = np.concatenate([t for t, _ in scene.meshes]) if scene.meshes else np.zeros((0, 3, 3))
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    shade = 0.42 + 0.46 * np.clip(normals @ _LIGHT_KEY, 0.0, 1.0) + 0.16 * np.clip(normals @ _LIGHT_FILL, 0.0, 1.0)
    base_rgb = np.concatenate([np.tile(c, (len(t), 1)) for t, c in scene.meshes])
    face_rgb = np.clip(base_rgb * shade[:, None], 0.0, 1.0)
    face_obj = np.concatenate([np.full(len(t), k) for k, (t, _) in enumerate(scene.meshes)])

    zbuf, rgb, nbuf, obuf = _rasterize(cam, tris, face_rgb, normals, face_obj)
    edge = _edges(zbuf, nbuf, obuf)[..., None]
    rgb = rgb * (1.0 - edge) + EDGE_RGB * edge

    W, H = cam.width, cam.height
    for pts, color, alpha, radius, bias in scene.lines:
        px, py, pz = cam.project(pts)
        r = radius * supersample
        ri = int(np.ceil(r))
        offs = [(dx, dy) for dy in range(-ri, ri + 1) for dx in range(-ri, ri + 1) if dx * dx + dy * dy <= r * r]
        # Coverage per pixel (max alpha of any sample landing there), then one blend
        cover = np.zeros((H, W))
        for dx, dy in offs:
            xi = np.round(px).astype(int) + dx
            yi = np.round(py).astype(int) + dy
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            xi, yi, zz, aa = xi[ok], yi[ok], pz[ok], alpha[ok]
            vis = zz <= zbuf[yi, xi] + bias
            np.maximum.at(cover, (yi[vis], xi[vis]), aa[vis])
        rgb = rgb * (1.0 - cover[..., None]) + color * cover[..., None]

    img = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8))
    if supersample > 1:
        img = img.resize((W // supersample, H // supersample), Image.LANCZOS)
    return img
