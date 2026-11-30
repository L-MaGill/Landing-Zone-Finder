"""Download REAL NAIP tiles (RGB+NIR, ~1 m/px) and 3DEP elevation around Florida cities.
RUN ON YOUR OWN MACHINE (needs internet). NOT TESTED in the build sandbox - verify the output
by opening /label. Usage:  py fetch_tiles.py --n 60
Single place:  py fetch_tiles.py --floridapoly     or   py fetch_tiles.py --place myspot 28.1477 -81.8511
Writes data/tiles/<city>_<i>.npy (600x600x4 uint8), <name>.dem.npy (float32), <name>.meta.json
"""
import argparse, io, json, math, os, random, sys, time
import numpy as np, httpx
from PIL import Image
from data_fetch import NAIP, DEM, UA

DATA = os.getenv("LZF_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
CITIES = {"orlando": (28.538, -81.379), "kissimmee": (28.292, -81.408), "tampa": (27.951, -82.458),
          "jacksonville": (30.332, -81.656), "miami": (25.762, -80.192), "gainesville": (29.651, -82.325),
          "tallahassee": (30.438, -84.281), "daytona": (29.211, -81.023), "lakeland": (28.039, -81.950),
          "ocala": (29.187, -82.140), "fortmyers": (26.640, -81.872), "pensacola": (30.421, -87.217)}
SIZE = 600


def bbox(lat, lon, size_m=SIZE):
    dlat = size_m / 111_320.0 / 2
    dlon = size_m / (111_320.0 * math.cos(math.radians(lat))) / 2
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def get(url, params):
    r = httpx.get(url, params=params, headers=UA, timeout=60)
    r.raise_for_status()
    return r.content


def fetch_one(lat, lon):
    b = bbox(lat, lon)
    p = {"bbox": ",".join(f"{v:.6f}" for v in b), "bboxSR": 4326, "imageSR": 4326,
         "size": f"{SIZE},{SIZE}", "format": "tiff", "f": "image"}
    naip = Image.open(io.BytesIO(get(NAIP, {**p, "bandIds": "0,1,2,3", "pixelType": "U8"})))
    arr = np.array(naip)
    if arr.ndim != 3 or arr.shape[2] < 4:
        raise ValueError(f"expected 4 bands, got shape {arr.shape}")
    dem = np.array(Image.open(io.BytesIO(get(DEM, {**p, "pixelType": "F32"}))), dtype=np.float32)
    date = None
    try:  # best-effort capture date (service field is `acquisition_date`; fall back to `Year`)
        q = httpx.get(NAIP.replace("exportImage", "query"), headers=UA, timeout=30, params={
            "geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "inSR": 4326,
            "spatialRel": "esriSpatialRelIntersects", "outFields": "acquisition_date,Year",
            "orderByFields": "acquisition_date DESC", "resultRecordCount": 1,
            "returnGeometry": "false", "f": "json"}).json()
        at = q["features"][0]["attributes"]
        ms = at.get("acquisition_date")
        if ms:
            date = time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))
        elif at.get("Year"):
            date = f"{int(at['Year'])}-06-30"  # year only: mid-year approximation
    except Exception as e:
        print("  (no capture date:", type(e).__name__, str(e)[:80] + ")")
    return arr[..., :4].astype(np.uint8), dem, date


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=60); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--place", nargs=3, metavar=("NAME", "LAT", "LON"), help="fetch one tile centered here")
    ap.add_argument("--floridapoly", action="store_true", help="fetch the Florida Polytechnic campus tile")
    a = ap.parse_args(); rnd = random.Random(a.seed)
    os.makedirs(os.path.join(DATA, "tiles"), exist_ok=True)
    if a.floridapoly:  # midpoint of two published campus coordinates; adjust LAT/LON if it misses the main buildings
        a.place = ["floridapoly", "28.1477", "-81.8511"]
    if a.place:
        name, la, lo = "place_" + "".join(c for c in a.place[0] if c.isalnum() or c in "_-")[:40], float(a.place[1]), float(a.place[2])
        img, dem, date = fetch_one(la, lo)
        np.save(os.path.join(DATA, "tiles", name + ".npy"), img)
        np.save(os.path.join(DATA, "tiles", name + ".dem.npy"), dem)
        json.dump({"lat": la, "lon": lo, "imagery_date": date, "source": "USGS NAIP + 3DEP"},
                  open(os.path.join(DATA, "tiles", name + ".meta.json"), "w"))
        print("saved", name, date, "- choose it in the Terrain dropdown (restart the server first)"); sys.exit(0)
    cities = list(CITIES.items()); ok = 0
    for i in range(a.n):
        city, (lat, lon) = cities[i % len(cities)]
        la, lo = lat + rnd.uniform(-0.06, 0.06), lon + rnd.uniform(-0.06, 0.06)
        name = f"{city}_{i:03d}"
        try:
            img, dem, date = fetch_one(la, lo)
        except Exception as e:
            print("skip", name, type(e).__name__, str(e)[:120]); continue
        np.save(os.path.join(DATA, "tiles", name + ".npy"), img)
        np.save(os.path.join(DATA, "tiles", name + ".dem.npy"), dem)
        json.dump({"lat": la, "lon": lo, "imagery_date": date, "source": "USGS NAIP + 3DEP"},
                  open(os.path.join(DATA, "tiles", name + ".meta.json"), "w"))
        ok += 1; print("saved", name, date); time.sleep(0.5)
    print(f"done: {ok}/{a.n} tiles in {DATA}/tiles")
