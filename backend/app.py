import io, json, os
from datetime import datetime, timezone
from functools import lru_cache
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image

import synth
from synth import make_scene, SIZE, CLASS_NAMES, KINDS, CENTER, TREES, BLDG
import segment as seg
from scoring import find_candidates, reachable, cell_to_latlon
import briefing
import label_api
from label_api import router as label_router, NAME_OK

app = FastAPI(title="Landing Zone Finder (PROTOTYPE - simulated data)")
COLORS = np.array([[110, 190, 90], [150, 150, 160], [60, 110, 200], [30, 90, 40], [200, 120, 90]], np.uint8)
FRONT = os.path.join(os.path.dirname(__file__), "..", "frontend")


def _tiles_dir():
    return os.path.join(label_api.DATA, "tiles")


def real_tiles():
    td = _tiles_dir()
    if not os.path.isdir(td):
        return []
    return sorted(f[:-4] for f in os.listdir(td) if f.endswith(".npy") and not f.endswith(".dem.npy"))


def _check_kind(kind: str):
    if kind in KINDS:
        return
    if kind.startswith("real:") and NAME_OK.match(kind[5:]) and kind[5:] in real_tiles():
        return
    raise HTTPException(422, "unknown scenario")


@lru_cache(maxsize=12)
def _scene(kind: str, seed: int):
    if kind.startswith("real:"):
        name = kind[5:]
        img = np.load(os.path.join(_tiles_dir(), name + ".npy"))
        dp = os.path.join(_tiles_dir(), name + ".dem.npy")
        dem = np.load(dp).astype(np.float32) if os.path.exists(dp) else np.zeros(img.shape[:2], np.float32)
        if dem.shape != img.shape[:2]:
            dem = np.zeros(img.shape[:2], np.float32)  # unknown terrain -> flat (flagged below)
        mp = os.path.join(_tiles_dir(), name + ".meta.json")
        m = json.load(open(mp)) if os.path.exists(mp) else {}
        meta = {"source": m.get("source", "real tile (unknown source)"), "imagery_date": m.get("imagery_date"),
                "simulated": False, "kind": kind, "center": [m.get("lat", CENTER[0]), m.get("lon", CENTER[1])]}
        s = {"img": img, "dem": dem, "meta": meta}
        s["pred"], s["conf"] = seg.segment(img)
        h = np.zeros(s["pred"].shape, np.float32)  # ASSUMED heights: no canopy/building data in this prototype
        h[s["pred"] == TREES] = 14.0; h[s["pred"] == BLDG] = 10.0
        s["height"] = h
        return s
    s = make_scene(seed, kind)
    s["pred"], s["conf"] = seg.segment(s["img"])
    return s


def _wind(missing: bool):
    if missing:
        return None
    # SIMULATED wind. Real mode: data_fetch.latest_wind(lat, lon)
    return {"speed_kt": 9.0, "from_deg": 90.0, "observed_at": datetime.now(timezone.utc).isoformat(), "simulated": True}


def _center(s):
    return tuple(s["meta"].get("center", CENTER))


def _cands(kind, seed, wind_missing, old_imagery):
    s = _scene(kind, seed)
    meta = dict(s["meta"])
    real = not meta.get("simulated", True)
    if meta.get("simulated", True):
        # demo toggle: pretend a recent capture date exists (still simulated); None = unknown -> UNVERIFIED
        meta["imagery_date"] = None if old_imagery else datetime.now(timezone.utc).date().isoformat()
    elif old_imagery:
        meta["imagery_date"] = None
    cands = find_candidates(s["pred"], s["conf"], s["dem"], s["height"], meta, wind=_wind(wind_missing), center=_center(s))
    if real and not seg.model_in_use():
        for c in cands:  # safe default: an unvalidated segmenter must not produce trusted sites
            c["status"] = "UNVERIFIED"; c["score"] = min(c["score"], 0.35)
            c["flags"].append("segmenter not validated on real imagery (no trained model)")
        cands.sort(key=lambda d: -d["score"])
        for i, c in enumerate(cands, 1):
            c["rank"] = i
    if real and not np.any(s["dem"]):
        for c in cands:
            c["flags"].append("no elevation data: slope unknown"); c["status"] = "UNVERIFIED"; c["score"] = min(c["score"], 0.35)
    return s, meta, cands


def _scenarios():
    out = [{"id": k, "label": v + " (simulated)"} for k, v in KINDS.items()]
    for n in real_tiles():
        mp = os.path.join(_tiles_dir(), n + ".meta.json")
        d = json.load(open(mp)).get("imagery_date") if os.path.exists(mp) else None
        out.append({"id": "real:" + n, "label": f"REAL aerial: {n} ({d or 'date unknown'})"})
    return out


@app.get("/api/scene")
def scene(seed: int = 7, kind: str = "suburb", wind_missing: bool = False, imagery_unknown: bool = False):
    _check_kind(kind)
    s, meta, cands = _cands(kind, seed, wind_missing, imagery_unknown)
    c = _center(s)
    nw, se = cell_to_latlon(0, 0, SIZE, c), cell_to_latlon(SIZE, SIZE, SIZE, c)
    route = [cell_to_latlon(SIZE * 0.5 + 40 * np.sin(t * 6), SIZE * t, SIZE, c) for t in np.linspace(0.02, 0.98, 40)]
    note = None
    if not meta.get("simulated", True):
        note = "REAL imagery. Segmentation " + ("uses your trained model." if seg.model_in_use()
               else "is NOT validated on real imagery (no trained model): all sites are UNVERIFIED.")
    return {"bbox": {"north": nw[0], "west": nw[1], "south": se[0], "east": se[1]},
            "route": route, "candidates": cands, "meta": meta, "wind": _wind(wind_missing), "classes": CLASS_NAMES,
            "scenarios": _scenarios(), "kind": kind, "note": note,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "disclaimer": "PROTOTYPE - SIMULATED DATA - NOT FOR OPERATIONAL USE"}


@app.get("/api/tile.png")
def tile(seed: int = 7, kind: str = "suburb", view: str = "class"):
    _check_kind(kind)
    s = _scene(kind, seed)
    arr = s["img"][..., :3] if view == "photo" else COLORS[s["pred"]]
    buf = io.BytesIO(); Image.fromarray(np.ascontiguousarray(arr)).save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")


class Emergency(BaseModel):
    seed: int = Field(7, ge=0, le=10_000)
    kind: str = Field("suburb", max_length=80)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    alt_m: float = Field(300, gt=0, le=3000)
    glide_ratio: float = Field(8, gt=0, le=30)
    question: str = Field("", max_length=300)
    wind_missing: bool = False
    imagery_unknown: bool = False

def _vision_filter(r, img, nw, se):
    """Gemini looks at ranked sites in batches. Veto anything not grass/pavement/rooftop. Any error = veto."""
    import math
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    from vision_check import classify_site
    bgr = cv2.cvtColor(np.ascontiguousarray(img).astype(np.uint8), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    m_per_px = abs(se[1] - nw[1]) * 111320 * math.cos(math.radians(nw[0])) / w

    def one(o):
        x = (o["lon"] - nw[1]) / (se[1] - nw[1]) * w
        y = (nw[0] - o["lat"]) / (nw[0] - se[0]) * h
        return classify_site(bgr, {"x": x, "y": y, "clear_radius_px": o["clear_radius_m"] / m_per_px})

    keep, vetoed = [], []
    opts = r["options"]
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i in range(0, len(opts), 4):
            batch = opts[i:i + 4]
            for o, (label, err) in zip(batch, ex.map(one, batch)):
                if err or label not in ("grass", "pavement", "rooftop"):
                    vetoed.append({"id": o["id"], "label": label, "error": err})
                else:
                    o["flags"].append("vision check agrees: " + label)
                    keep.append(o)
            if len(keep) >= 3:
                break
    print("VISION RESULT:", vetoed, flush=True)
    keep = keep[:3]
    for i, o in enumerate(keep, 1):
        o["rank"] = i
    return {**r, "options": keep}, vetoed

@app.post("/api/emergency")
def emergency(e: Emergency):
    _check_kind(e.kind)
    s, meta, cands = _cands(e.kind, e.seed, e.wind_missing, e.imagery_unknown)
    c = _center(s)
    nw, se = cell_to_latlon(0, 0, SIZE, c), cell_to_latlon(SIZE, SIZE, SIZE, c)
    if not (se[0] <= e.lat <= nw[0] and nw[1] <= e.lon <= se[1]):
        raise HTTPException(422, "position outside scanned area")
    use_vision = e.kind.startswith("real:") and os.getenv("LZF_VISION") == "1"
    r = reachable(cands, e.lat, e.lon, e.alt_m, e.glide_ratio, top_n=20 if use_vision else 3)
    vetoed = []
    if use_vision:
        r, vetoed = _vision_filter(r, s["img"], nw, se)
    facts = {**r, "data_note": f"{meta['source']}; imagery_date={meta['imagery_date']}; wind={'missing' if e.wind_missing else 'simulated'}"}
    return {**r, "vision_vetoed": vetoed, "brief": briefing.brief(facts, e.question), "requires_human_confirmation": True}


app.include_router(label_router)
app.mount("/static", StaticFiles(directory=FRONT), name="static")


@app.get("/label")
def label_page():
    return FileResponse(os.path.join(FRONT, "label.html"))


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONT, "index.html"))
