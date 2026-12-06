"""Ground-plane ("Mode 7") first-person camera for flat race tracks.

Builds a top-down colour texture of the track once (tarmac, kerbs, grass, start line),
then renders a forward camera view per frame with one vectorised lookup.
No 3D engine, no GPU, deterministic, headless.
"""
import cv2
import numpy as np


def build_texture(xs, ys, w_left, w_right, res=0.025, margin=8.0, seed=0, palette=None):
    """Rasterise a top-down texture from a closed centreline (metres)."""
    rng = np.random.default_rng(seed)
    pal = dict(
        tarmac=(72, 72, 78), tarmac_noise=10, grass=(48, 110, 52), grass_noise=14,
        kerb_a=(200, 30, 30), kerb_b=(235, 235, 235), line=(230, 230, 230),
    )
    if palette:
        pal.update(palette)
    x0, y0 = xs.min() - margin, ys.min() - margin
    W = int((xs.max() + margin - x0) / res)
    H = int((ys.max() + margin - y0) / res)

    # distance from every texel to the centreline (in metres)
    cl = np.zeros((H, W), np.uint8)
    pts = np.stack([(xs - x0) / res, (ys - y0) / res], 1).astype(np.int32)
    cv2.polylines(cl, [pts], True, 255, 1)
    dist = cv2.distanceTransform(255 - cl, cv2.DIST_L2, 5) * res
    half_w = float(np.mean((w_left + w_right) / 2))

    img = np.empty((H, W, 3), np.float32)
    img[:] = pal["grass"]
    img += rng.normal(0, pal["grass_noise"], (H, W, 1))
    road = dist <= half_w
    img[road] = pal["tarmac"]
    img[road] += rng.normal(0, pal["tarmac_noise"], (road.sum(), 1))

    # kerbs: red/white stripes in a band at the track edge
    yy, xx = np.mgrid[0:H, 0:W]
    stripe = (((xx + yy) * res / 0.5).astype(int) % 2) == 0
    kerb = (dist > half_w - 0.18) & (dist <= half_w + 0.12)
    img[kerb & stripe] = pal["kerb_a"]
    img[kerb & ~stripe] = pal["kerb_b"]

    # white edge line just inside the kerb
    edge = (dist > half_w - 0.24) & (dist <= half_w - 0.18)
    img[edge] = pal["line"]

    # chequered start/finish line across the track at the first centreline point
    d = np.array([xs[1] - xs[0], ys[1] - ys[0]]); d /= np.linalg.norm(d)
    px, py = xx * res + x0 - xs[0], yy * res + y0 - ys[0]
    along = px * d[0] + py * d[1]
    across = -px * d[1] + py * d[0]
    sf = (np.abs(along) < 0.15) & (np.abs(across) < half_w - 0.18)
    cheq = ((np.floor(along / 0.1) + np.floor(across / 0.1)) % 2) == 0
    img[sf & cheq] = 20
    img[sf & ~cheq] = 240

    tex = np.clip(img, 0, 255).astype(np.uint8)
    return tex, (x0, y0, res)


class PovCamera:
    def __init__(self, texture, tex_origin, width=160, height=120, hfov_deg=100.0,
                 cam_height=0.20, pitch_deg=8.0, supersample=2, max_dist=40.0,
                 sky_top=(90, 140, 210), sky_horizon=(190, 210, 230)):
        self.tex = texture
        self.x0, self.y0, self.res = tex_origin
        self.W, self.H, self.ss = width, height, supersample
        w, h = width * supersample, height * supersample
        f = (w / 2) / np.tan(np.radians(hfov_deg) / 2)
        u = np.arange(w) - w / 2 + 0.5
        v = np.arange(h) - h / 2 + 0.5
        uu, vv = np.meshgrid(u, v)
        # camera rays: forward = +x, left = +y, up = +z ; pitched down by pitch_deg
        p = np.radians(pitch_deg)
        dx = f * np.cos(p) - vv * np.sin(p)
        dz = -f * np.sin(p) - vv * np.cos(p)
        dy = -uu
        ground = dz < -1e-6
        t = np.where(ground, cam_height / np.maximum(-dz, 1e-6), 0)
        self.gx = (dx * t).astype(np.float32)           # metres ahead
        self.gy = (dy * t).astype(np.float32)           # metres left
        dist = np.hypot(self.gx, self.gy)
        self.ground = ground & (dist < max_dist)
        self.fog = np.clip(dist / max_dist, 0, 1)[..., None].astype(np.float32) ** 1.5
        # sky gradient for non-ground pixels
        rows = np.linspace(0, 1, h)[:, None, None]
        sky = (1 - rows) * np.array(sky_top) + rows * np.array(sky_horizon)
        self.sky = np.broadcast_to(sky, (h, w, 3)).astype(np.float32)
        self.horizon = np.array(sky_horizon, np.float32)

    def render(self, x, y, theta):
        c, s = np.cos(theta), np.sin(theta)
        wx = x + c * self.gx - s * self.gy
        wy = y + s * self.gx + c * self.gy
        col = ((wx - self.x0) / self.res).astype(np.int32)
        row = ((wy - self.y0) / self.res).astype(np.int32)
        Ht, Wt = self.tex.shape[:2]
        inside = self.ground & (col >= 0) & (col < Wt) & (row >= 0) & (row < Ht)
        out = self.sky.copy()
        g = self.tex[np.clip(row, 0, Ht - 1), np.clip(col, 0, Wt - 1)].astype(np.float32)
        g = g * (1 - self.fog) + self.horizon * self.fog
        out[inside] = g[inside]
        if self.ss > 1:
            out = cv2.resize(out, (self.W, self.H), interpolation=cv2.INTER_AREA)
        return out.astype(np.uint8)
