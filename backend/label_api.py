"""Point-labeling backend. Tiles: DATA/tiles/<name>.npy (HxWx4 uint8) ; labels: DATA/labels/<name>.json.
Labels are lists of [y, x, class]. Local use only - do not expose publicly."""
import io, json, os, re, zlib
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from PIL import Image

DATA = os.getenv("LZF_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
router = APIRouter(prefix="/api/label")
NAME_OK = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
N_POINTS = 25


def _dirs():
    return os.path.join(DATA, "tiles"), os.path.join(DATA, "labels")


def _check(name):
    if not NAME_OK.match(name):
        raise HTTPException(422, "bad tile name")
    p = os.path.join(_dirs()[0], name + ".npy")
    if not os.path.exists(p):
        raise HTTPException(404, "no such tile")
    return p


@router.get("/tiles")
def tiles():
    td, ld = _dirs()
    if not os.path.isdir(td):
        return []
    out = []
    for f in sorted(os.listdir(td)):
        if f.endswith(".npy") and not f.endswith(".dem.npy"):  # elevation files are not photo tiles
            n = f[:-4]
            lp = os.path.join(ld, n + ".json")
            k = len(json.load(open(lp))) if os.path.exists(lp) else 0
            out.append({"name": n, "labeled": k})
    return out


@router.get("/tile/{name}.png")
def tile_png(name: str):
    img = np.load(_check(name))
    buf = io.BytesIO(); Image.fromarray(img[..., :3]).save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")


@router.get("/points/{name}")
def points(name: str):
    img = np.load(_check(name))
    h, w = img.shape[:2]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    pts = [[int(rng.integers(8, h - 8)), int(rng.integers(8, w - 8))] for _ in range(N_POINTS)]
    lp = os.path.join(_dirs()[1], name + ".json")
    return {"size": [h, w], "points": pts, "saved": json.load(open(lp)) if os.path.exists(lp) else []}


@router.post("/{name}")
def save(name: str, labels: list[list[int]]):
    img = np.load(_check(name)); h, w = img.shape[:2]
    clean = []
    for l in labels[:500]:
        if len(l) == 3 and 0 <= l[0] < h and 0 <= l[1] < w and 0 <= l[2] <= 4:
            clean.append([int(l[0]), int(l[1]), int(l[2])])
    os.makedirs(_dirs()[1], exist_ok=True)
    json.dump(clean, open(os.path.join(_dirs()[1], name + ".json"), "w"))
    return {"saved": len(clean)}
