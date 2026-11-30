"""All safety-relevant math lives here, in plain code (never in the LLM)."""
import math
from datetime import date
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, sobel
from synth import GRASS, PAVE, WATER, TREES, BLDG, RES_M, CENTER

# Aircraft profile (illustrative eVTOL / EMS helicopter pad needs)
REQUIRED_RADIUS_M = 12.0   # clear circle radius
MAX_SLOPE_DEG = 7.0
OBSTACLE_BUFFER_M = 10.0   # desired clearance beyond circle edge
MAX_IMAGERY_AGE_DAYS = 2 * 365
MAX_WIND_KT_FOR_PAD = 25.0

WEIGHTS = {"clear_margin": 0.30, "slope": 0.25, "surface": 0.15,
           "obstacle_buffer": 0.15, "approach": 0.10, "confidence": 0.05}


def slope_deg(dem):
    gy = sobel(dem, axis=0) / (8 * RES_M)
    gx = sobel(dem, axis=1) / (8 * RES_M)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def cell_to_latlon(y, x, size, center=CENTER):
    """Local tile -> lat/lon (flat-earth approx, fine at ~1 km)."""
    dy = (size / 2 - y) * RES_M
    dx = (x - size / 2) * RES_M
    lat = center[0] + dy / 111_320.0
    lon = center[1] + dx / (111_320.0 * math.cos(math.radians(center[0])))
    return lat, lon


def latlon_to_cell(lat, lon, size, center=CENTER):
    dy = (lat - center[0]) * 111_320.0
    dx = (lon - center[1]) * 111_320.0 * math.cos(math.radians(center[0]))
    return size / 2 - dy / RES_M, size / 2 + dx / RES_M


def approach_clear(height, y, x, bearing_deg, length=80, pad_h=0.0, max_angle=8.0):
    """Clear 8-degree obstacle-free glide path along `bearing` (0=N, clockwise).
    Returns fraction of path samples clear."""
    b = math.radians(bearing_deg)
    ok = n = 0
    for d in range(15, length, 3):
        yy = int(round(y - d * math.cos(b) / RES_M)); xx = int(round(x + d * math.sin(b) / RES_M))
        if not (0 <= yy < height.shape[0] and 0 <= xx < height.shape[1]):
            continue
        n += 1
        allowed = d * math.tan(math.radians(max_angle))
        if height[yy, xx] <= allowed:
            ok += 1
    return ok / n if n else 0.0


def find_candidates(cls, conf, dem, height, meta, wind=None, today=None, max_n=12, center=CENTER):
    """wind: dict(speed_kt, from_deg, observed_at) or None (unknown -> safe default)."""
    today = today or date.today()
    size = cls.shape[0]
    slope = slope_deg(dem)
    landable = np.isin(cls, [GRASS, PAVE]) & (slope <= MAX_SLOPE_DEG)
    edt = distance_transform_edt(landable) * RES_M
    obst = np.isin(cls, [TREES, BLDG, WATER])
    obst_dist = distance_transform_edt(~obst) * RES_M

    peaks = (edt == maximum_filter(edt, size=int(REQUIRED_RADIUS_M * 2))) & (edt >= REQUIRED_RADIUS_M)
    ys, xs = np.nonzero(peaks)
    # drop peaks whose landing circle would cross the tile edge (no data beyond it)
    m = int(np.ceil(REQUIRED_RADIUS_M / RES_M)) + 5
    inside = (ys >= m) & (ys < size - m) & (xs >= m) & (xs < size - m)
    ys, xs = ys[inside], xs[inside]
    order = np.argsort(-edt[ys, xs])
    picked = []
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        if any(math.hypot(y - py, x - px) < max(2.5 * REQUIRED_RADIUS_M, edt[py, px] / RES_M) for py, px in picked):
            continue
        picked.append((y, x))
        if len(picked) >= max_n:
            break

    # data freshness -> safe default
    img_date = meta.get("imagery_date")
    if img_date:
        age_days = (today - date.fromisoformat(img_date)).days
        stale = age_days > MAX_IMAGERY_AGE_DAYS
    else:
        age_days, stale = None, True  # unknown date = unverified

    out = []
    yy, xx = np.mgrid[0:size, 0:size]
    for k, (y, x) in enumerate(picked):
        r_clear = float(edt[y, x])
        mask = (yy - y) ** 2 + (xx - x) ** 2 <= (REQUIRED_RADIUS_M / RES_M) ** 2
        mean_slope = float(slope[mask].mean())
        max_slope = float(slope[mask].max())
        surf_frac_pave = float((cls[mask] == PAVE).mean())
        buf = float(obst_dist[y, x])  # distance from pad centre to nearest obstacle
        c = float(conf[mask].mean())

        # wind -> preferred approach = into the wind
        if wind and wind.get("from_deg") is not None:
            best_b = wind["from_deg"]
            ap_best = approach_clear(height, y, x, best_b)
            wind_ok = wind["speed_kt"] <= MAX_WIND_KT_FOR_PAD
        else:
            # unknown wind: take best of 4 cardinal approaches, flag as unknown
            cands = [(approach_clear(height, y, x, b), b) for b in (0, 90, 180, 270)]
            ap_best, best_b = max(cands)
            wind_ok = None

        parts = {
            "clear_margin": min(1.0, (r_clear - REQUIRED_RADIUS_M) / REQUIRED_RADIUS_M + 0.4),
            "slope": max(0.0, 1.0 - mean_slope / MAX_SLOPE_DEG),
            "surface": 0.6 + 0.4 * surf_frac_pave,
            "obstacle_buffer": min(1.0, buf / (REQUIRED_RADIUS_M + OBSTACLE_BUFFER_M)),
            "approach": ap_best,
            "confidence": c,
        }
        score = sum(WEIGHTS[k_] * parts[k_] for k_ in WEIGHTS)

        flags = []
        status = "CANDIDATE"
        if stale:
            status = "UNVERIFIED"; score = min(score, 0.35)
            flags.append("imagery date unknown/stale" if age_days is None else f"imagery {age_days} days old")
        if wind is None:
            status = "UNVERIFIED"; score = min(score, 0.5)
            flags.append("wind data missing")
        elif wind_ok is False:
            status = "UNVERIFIED"; score = min(score, 0.3)
            flags.append(f"wind {wind['speed_kt']:.0f} kt exceeds pad limit")
        if c < 0.5:
            flags.append("low segmentation confidence")
        if max_slope > MAX_SLOPE_DEG:
            flags.append("local slope spike")

        lat, lon = cell_to_latlon(y, x, size, center)
        out.append({
            "id": f"S{k + 1}", "cell": [y, x], "lat": lat, "lon": lon,
            "clear_radius_m": round(r_clear, 1), "mean_slope_deg": round(mean_slope, 1),
            "pavement_frac": round(surf_frac_pave, 2), "obstacle_dist_m": round(buf, 1),
            "approach_bearing_deg": best_b, "approach_clear_frac": round(ap_best, 2),
            "seg_confidence": round(c, 2), "score": round(score, 3),
            "score_parts": {k_: round(v, 3) for k_, v in parts.items()},
            "status": status, "flags": flags,
        })
    out.sort(key=lambda d: -d["score"])
    for rank, d in enumerate(out, 1):
        d["rank"] = rank
    return out


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def reachable(cands, lat, lon, alt_m, glide_ratio, top_n=3):
    """Glide-range filter + ranking. Range = altitude * L/D (still-air, with 0.7 safety factor)."""
    rng = alt_m * glide_ratio * 0.7
    res = []
    for c in cands:
        d = haversine_m(lat, lon, c["lat"], c["lon"])
        e = dict(c, distance_m=round(d), reachable=d <= rng)
        res.append(e)
    ok = [r for r in res if r["reachable"]]
    # rank: quality first, then proximity (distance penalty up to 0.3)
    ok.sort(key=lambda r: -(r["score"] - 0.3 * min(1.0, r["distance_m"] / max(rng, 1))))
    for i, r in enumerate(ok, 1):
        r["quality_rank"] = r["rank"]  # rank by site quality alone
        r["rank"] = i                  # rank for this emergency (quality + proximity)
    return {"glide_range_m": round(rng), "options": ok[:top_n], "n_unreachable": len(res) - len(ok)}
