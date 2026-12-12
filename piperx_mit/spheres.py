"""Collision-sphere fitting for cuRobo (and the MuJoCo validator geoms).

Every link is approximated by spheres that cover its surface samples:
k-means over area-weighted surface points, each sphere's radius is the
farthest point assigned to it, and k grows until every radius is <= r_max.
Deterministic (fixed seed, farthest-point init), so rebuilding gives the
same file. Radii are rounded up to 1 mm, which keeps the cover after rounding.
"""

import struct
from pathlib import Path

import numpy as np

SEED = 0


def load_stl(path):
    """Binary STL triangles, shape (n, 3, 3), in the file's units (m here)."""
    data = Path(path).read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + 50 * n],
                        dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    if len(rec) != n:
        raise ValueError(f"{path}: truncated or ASCII STL")
    return rec["v"].reshape(n, 3, 3).astype(float)


def sample_triangles(tris, n=4000, seed=SEED):
    """Area-weighted surface samples plus every vertex."""
    rng = np.random.default_rng(seed)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(tris), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])
    return np.vstack([pts, np.unique(tris.reshape(-1, 3), axis=0)])


def box_points(half, pos=(0, 0, 0), R=None, step=0.004):
    """Surface grid of a box (half sizes), transformed by (R, pos)."""
    half = np.asarray(half, float)
    axes = [np.linspace(-h, h, max(2, int(np.ceil(2 * h / step)) + 1)) for h in half]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    on_face = np.any(np.isclose(np.abs(g), half), axis=1)
    pts = g[on_face]
    R = np.eye(3) if R is None else np.asarray(R, float)
    return pts @ R.T + np.asarray(pos, float)


def _kmeans(points, k, iters=25):
    centers = [points[np.argmax(np.linalg.norm(points - points.mean(0), axis=1))]]
    d = np.linalg.norm(points - centers[0], axis=1)
    for _ in range(1, k):
        centers.append(points[np.argmax(d)])
        d = np.minimum(d, np.linalg.norm(points - centers[-1], axis=1))
    centers = np.array(centers)
    for _ in range(iters):
        label = np.argmin(np.linalg.norm(points[:, None] - centers[None], axis=2), axis=1)
        for i in range(k):
            members = points[label == i]
            if len(members):
                centers[i] = members.mean(0)
    label = np.argmin(np.linalg.norm(points[:, None] - centers[None], axis=2), axis=1)
    spheres = []
    for i in range(k):
        members = points[label == i]
        if not len(members):
            continue
        # The bounding-box middle usually encloses a cluster tighter than its mean.
        best = None
        for c in (centers[i], 0.5 * (members.min(0) + members.max(0))):
            r = np.linalg.norm(members - c, axis=1).max()
            if best is None or r < best[1]:
                best = (c, r)
        spheres.append(best)
    return spheres


def fit_spheres(points, r_max, max_spheres=40):
    """[(center (3,), radius)] covering every point, each radius <= r_max if possible."""
    points = np.asarray(points, float)
    if len(points) > 6000:
        rng = np.random.default_rng(SEED)
        keep = rng.choice(len(points), 6000, replace=False)
        sub = points[keep]
    else:
        sub = points
    for k in range(1, max_spheres + 1):
        spheres = _kmeans(sub, k)
        if max(r for _, r in spheres) <= r_max:
            break
    # Re-grow radii over the full point set so the cover holds for all of it.
    centers = np.array([c for c, _ in spheres])
    label = np.argmin(np.linalg.norm(points[:, None] - centers[None], axis=2), axis=1)
    out = []
    for i, c in enumerate(centers):
        members = points[label == i]
        r = np.linalg.norm(members - c, axis=1).max() if len(members) else 0.0
        if r > 0:
            out.append((np.round(c, 4), float(np.ceil((r + 1e-4) * 1000) / 1000)))
    return out


def uncovered(points, spheres):
    """Largest distance by which a point lies outside every sphere (<= 0: covered)."""
    centers = np.array([c for c, _ in spheres])
    radii = np.array([r for _, r in spheres])
    gap = np.linalg.norm(np.asarray(points, float)[:, None] - centers[None], axis=2) - radii[None]
    return float(gap.min(axis=1).max())


def transform_spheres(spheres, R, p):
    return [(np.asarray(R) @ c + np.asarray(p), r) for c, r in spheres]
