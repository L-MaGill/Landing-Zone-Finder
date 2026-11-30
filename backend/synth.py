"""SIMULATED scene generators. Everything produced here is synthetic and must be labeled as such in the UI.
Real mode swaps this for NAIP + 3DEP tiles (see fetch_tiles.py / app.py).

Class codes: 0 grass, 1 pavement, 2 water, 3 trees, 4 building
Kinds: suburb, city, campus, forest
"""
import numpy as np
from scipy.ndimage import gaussian_filter

GRASS, PAVE, WATER, TREES, BLDG = 0, 1, 2, 3, 4
CLASS_NAMES = ["grass", "pavement", "water", "trees", "building"]
SIZE = 600  # cells
RES_M = 1.0  # metres per cell
CENTER = (28.2920, -81.4076)  # simulated scenes sit here (Kissimmee, FL); not a real place

KINDS = {"suburb": "Suburban park", "city": "Downtown city", "campus": "College campus", "forest": "Dense forest"}


def _noise(rng, sigma, size=SIZE):
    n = gaussian_filter(rng.standard_normal((size, size)), sigma)
    return (n - n.mean()) / (n.std() + 1e-9)


def _rect(cls, y, x, h, w, val):
    y0, x0 = max(int(y), 0), max(int(x), 0)
    cls[y0:max(int(y + h), 0), x0:max(int(x + w), 0)] = val


def _disk(cls, cy, cx, r, val):
    yy, xx = np.ogrid[:SIZE, :SIZE]
    cls[(yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2] = val


def _terrain(rng, relief=2.0, slope=0.04, ridge=True):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    dem = 20 + relief * _noise(rng, 40) + slope * xx
    if ridge:
        r = int(rng.integers(150, 450))
        dem += 25 * np.exp(-((xx - r) ** 2) / (2 * 25 ** 2))
    return dem


# ---------- generators: return (class_map, dem, building_height_range, tree_height_range) ----------
def _suburb(rng):
    cls = np.zeros((SIZE, SIZE), np.uint8)
    cls[_noise(rng, 18) > 0.7] = TREES
    cls[_noise(rng, 30) > 1.25] = WATER
    for _ in range(3):
        if rng.random() < 0.5:
            y = int(rng.integers(50, SIZE - 50)); _rect(cls, y, 0, 8, SIZE, PAVE)
        else:
            x = int(rng.integers(50, SIZE - 50)); _rect(cls, 0, x, SIZE, 8, PAVE)
    for _ in range(3):
        y, x = rng.integers(40, SIZE - 120, 2); h, w = rng.integers(40, 80, 2)
        _rect(cls, y, x, h, w, PAVE)
    for _ in range(14):
        y, x = rng.integers(10, SIZE - 40, 2); h, w = rng.integers(10, 30, 2)
        _rect(cls, y, x, h, w, BLDG)
    return cls, _terrain(rng), (8, 18), (12, 16)


def _city(rng):
    cls = np.full((SIZE, SIZE), BLDG, np.uint8)
    # street grid
    ys = list(range(int(rng.integers(40, 70)), SIZE, int(rng.integers(100, 125))))
    xs = list(range(int(rng.integers(40, 70)), SIZE, int(rng.integers(100, 125))))
    for y in ys: _rect(cls, y, 0, 12, SIZE, PAVE)
    for x in xs: _rect(cls, 0, x, SIZE, 12, PAVE)
    # river band
    xx = np.arange(SIZE)
    cy = (SIZE * 0.78 + 25 * np.sin(xx / 70.0)).astype(int)
    for x in range(SIZE):
        cls[max(cy[x] - 14, 0):cy[x] + 14, x] = WATER
    # blocks: some parks, some parking lots, rest buildings
    eb_y, eb_x = [0] + [y + 12 for y in ys], [0] + [x + 12 for x in xs]
    en_y, en_x = ys + [SIZE], xs + [SIZE]
    for y0, y1 in zip(eb_y, en_y):
        for x0, x1 in zip(eb_x, en_x):
            r = rng.random()
            if r < 0.20 and (y1 - y0) > 60 and (x1 - x0) > 60:  # park
                blk = cls[y0:y1, x0:x1]; blk[blk == BLDG] = GRASS
                for _ in range(3):  # a few trees
                    _disk(cls, rng.integers(y0 + 5, y1 - 5), rng.integers(x0 + 5, x1 - 5), 5, TREES)
            elif r < 0.32:  # parking lot
                blk = cls[y0:y1, x0:x1]; blk[blk == BLDG] = PAVE
            else:  # mixed buildings with narrow alleys
                if rng.random() < 0.6:
                    _rect(cls, y0 + (y1 - y0) // 2 - 2, x0, 4, x1 - x0, PAVE)
    return cls, _terrain(rng, relief=0.5, slope=0.0, ridge=False), (14, 45), (10, 14)


def _campus(rng):
    cls = np.zeros((SIZE, SIZE), np.uint8)
    cls[_noise(rng, 14) > 1.15] = TREES
    cy, cx = 300, 300
    _rect(cls, cy - 55, cx - 90, 110, 180, GRASS)                 # central quad (clear of trees)
    _rect(cls, cy - 2, cx - 90, 4, 180, PAVE); _rect(cls, cy - 55, cx - 2, 110, 4, PAVE)  # paths
    for i in range(10):                                           # ring of buildings
        ang = 2 * np.pi * i / 10
        by, bx = cy + 135 * np.sin(ang) - 15, cx + 190 * np.cos(ang) - 25
        _rect(cls, by, bx, rng.integers(25, 40), rng.integers(40, 65), BLDG)
    _rect(cls, 60, 40, 55, 110, PAVE); _rect(cls, 480, 420, 60, 120, PAVE)  # parking lots
    _rect(cls, 470, 60, 90, 130, GRASS); _disk(cls, 515, 125, 30, PAVE); _disk(cls, 515, 125, 20, GRASS)  # athletic field + track
    _disk(cls, 110, 480, 32, WATER)                               # pond
    _rect(cls, 0, 0, SIZE, 3, PAVE); _rect(cls, 0, 0, 3, SIZE, PAVE)
    return cls, _terrain(rng, relief=1.0, slope=0.01, ridge=False), (10, 24), (10, 15)


def _forest(rng):
    cls = np.full((SIZE, SIZE), TREES, np.uint8)
    cls[_noise(rng, 25) > 1.9] = WATER
    cls[_noise(rng, 6) > 2.0] = GRASS                             # tiny gaps - too small to land in
    _disk(cls, rng.integers(80, 520), rng.integers(80, 520), 17, GRASS)  # one real clearing
    _disk(cls, rng.integers(80, 520), rng.integers(80, 520), 8, GRASS)   # a clearing that's too small
    # winding dirt track
    xx = np.arange(SIZE); cy = (SIZE * 0.3 + 40 * np.sin(xx / 60.0)).astype(int)
    for x in range(SIZE):
        cls[cy[x]:cy[x] + 4, x] = PAVE
    return cls, _terrain(rng, relief=2.5, slope=0.03, ridge=False), (6, 10), (18, 28)


GENERATORS = {"suburb": _suburb, "city": _city, "campus": _campus, "forest": _forest}


def make_scene(seed: int = 7, kind: str = "suburb"):
    if kind not in GENERATORS:
        raise ValueError(f"unknown kind {kind}")
    rng = np.random.default_rng(seed)
    cls, dem, bh, th = GENERATORS[kind](rng)
    height = np.zeros(cls.shape, np.float32)
    nt, nb = int((cls == TREES).sum()), int((cls == BLDG).sum())
    height[cls == TREES] = th[0] + (th[1] - th[0]) * rng.random(nt)
    height[cls == BLDG] = bh[0] + (bh[1] - bh[0]) * rng.random(nb)

    means = {GRASS: (70, 120, 60, 200), PAVE: (120, 120, 125, 90), WATER: (30, 50, 70, 15),
             TREES: (35, 80, 35, 170), BLDG: (150, 140, 130, 100)}
    img = np.zeros((SIZE, SIZE, 4), np.float32)
    for c, m in means.items():
        img[cls == c] = m
    img += rng.normal(0, 14, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    meta = {"source": f"SIMULATED ({KINDS[kind]} scene generator)", "imagery_date": None,
            "simulated": True, "seed": seed, "kind": kind, "center": list(CENTER)}
    return {"truth": cls, "img": img, "dem": dem.astype(np.float32), "height": height, "meta": meta}
