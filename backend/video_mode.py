"""Drone-video mode (PROTOTYPE): find possible landing spots in video frames.

Pipeline (all numbers computed in code, no LLM involved):
  1. Read a frame every STEP seconds, shrink it.
  2. Quality gate: black / blurry / too-dark frames get NO recommendation (safe default).
  3. Unsupervised clustering: KMeans groups pixels by color + texture (no labels needed).
     Cluster NAMES are guesses made from average color, so they are shown as guesses.
  4. Cross-check: an independent simple color rule also labels each pixel.
     Where the clusters and the rule disagree, that area is NOT trusted.
  5. Clear circle: the biggest circle of trusted ground: smooth GREEN ground, or (--surfaces all) very smooth flat hard surfaces such as roofs, lots and plazas. Rough/dark green = maybe trees, never trusted. Hard surfaces get a lower score cap because they could be a wall, road or water (distance transform).
     Pixels -> meters uses the altitude YOU type in and an ASSUMED camera angle of view.
  6. Vision check (vision_check.py): Gemini must confirm the circle is grass / pavement / rooftop.
     Water, trees, vehicles, people, walls, 'unsure' or any error = VETO (safe default).
  7. Slope and obstacle height are unknown in plain video, so every site is UNVERIFIED
     and the score is capped. A human makes the final decision.

Run:  py video_mode.py path\\to\\video.mp4 --alt 10 --out video_out   (needs GOOGLE_CLOUD_PROJECT for the vision check; --vision off to skip)
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from sklearn.cluster import KMeans

DISCLAIMER = "PROTOTYPE - drone video, no slope or height data - NOT FOR OPERATIONAL USE. A human decides."
SCORE_CAP = 0.35          # no slope/height info -> never a high score
MIN_BRIGHT = 25           # below this the frame is basically black
MIN_SHARP = 40.0          # Laplacian variance below this = too blurry (checked on 320 px wide frame)
K = 5
ROUGH_TEX = 16.0         # lawn measured ~4-13, tree canopy ~20-35 (local gray std)
MIN_GROUND_BRIGHT = 60   # tree shadows/canopy are dark (applies to grass)
HARD_TEX = 8.0           # flat hard surfaces (roof, lot, plaza) must be very smooth; cars/AC units/edges add texture
HARD_MIN_VAL, HARD_MAX_SAT = 35, 60
HARD_SCORE_CAP = 0.25    # hard surfaces could be roof, wall, road or water -> even lower cap than grass


def read_frames(path, step_s=2.0, width=320):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % max(1, int(round(step_s * fps))) == 0:
            h = int(frame.shape[0] * width / frame.shape[1])
            out.append((i / fps, cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA)))
        i += 1
    cap.release()
    return out, fps, total


def quality(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bright = float(gray.mean())
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    flags = []
    if bright < MIN_BRIGHT:
        flags.append("frame is black or far too dark")
    if sharp < MIN_SHARP:
        flags.append("frame is too blurry")
    return bright, sharp, flags


def pixel_features(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (7, 7))
    tex = np.sqrt(np.clip(cv2.blur(gray * gray, (7, 7)) - mean * mean, 0, None))
    f = np.dstack([lab[..., 0] * 0.5, lab[..., 1], lab[..., 2], tex * 2.0])
    return f.reshape(-1, 4)


def rule_labels(bgr):
    """Independent check. 0 = green ground, 1 = gray hard surface, 2 = other."""
    b, g, r = [c.astype(np.float32) for c in cv2.split(bgr)]
    exg = 2 * g - r - b
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
    out = np.full(bgr.shape[:2], 2, np.uint8)
    out[exg > 12] = 0
    out[(sat < HARD_MAX_SAT) & (val > HARD_MIN_VAL) & (exg <= 12)] = 1
    return out


def name_clusters(centers_bgr):
    """Guess a name per cluster from its average color. These are guesses, not facts."""
    names = []
    for b, g, r in centers_bgr:
        px = np.uint8([[[b, g, r]]])
        h, s, v = cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0]
        exg = 2 * g - r - b
        if exg > 12:
            names.append(0)
        elif s < HARD_MAX_SAT and v > HARD_MIN_VAL:
            names.append(1)
        else:
            names.append(2)
    return np.array(names, np.uint8)


NAMES = {0: "green ground", 1: "gray hard surface", 2: "other / unsure"}


def fit_clusters(frames):
    rng = np.random.default_rng(0)
    pool = []
    for _, bgr in frames:
        f = pixel_features(bgr)
        pool.append(f[rng.choice(len(f), size=min(4000, len(f)), replace=False)])
    km = KMeans(n_clusters=K, n_init=5, random_state=0).fit(np.vstack(pool))
    return km


def cluster_frame(km, bgr):
    lab = km.predict(pixel_features(bgr)).reshape(bgr.shape[:2]).astype(np.uint8)
    lab = cv2.medianBlur(lab, 5)
    # average BGR per cluster (this frame) -> guess names
    cents = np.array([bgr[lab == k].mean(axis=0) if np.any(lab == k) else [0, 0, 0] for k in range(K)])
    return lab, name_clusters(cents)


def analyze_frame(km, t, bgr, alt_m, fov_deg, need_r_m, surfaces="all"):
    h, w = bgr.shape[:2]
    bright, sharp, qflags = quality(bgr)
    rec = {"t_s": round(t, 1), "brightness": round(bright, 1), "sharpness": round(sharp, 1),
           "flags": list(qflags), "status": "NO RECOMMENDATION", "site": None}
    if qflags:
        return rec, None
    lab, cname = cluster_frame(km, bgr)
    guess = cname[lab]                       # cluster-based guess per pixel
    rule = rule_labels(bgr)                  # independent rule per pixel
    agree = guess == rule
    # Only GREEN ground can be a candidate. Gray could be pavement, but also a wall or roof,
    # and color alone cannot tell them apart -> gray is never trusted (safe default).
    # Treetops are green too, but rough and dark. Lawn is smooth. Rough/dark areas are never trusted.
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu = cv2.blur(gray, (7, 7))
    tex = cv2.blur(np.sqrt(np.clip(cv2.blur(gray * gray, (7, 7)) - mu * mu, 0, None)), (9, 9))
    rough_or_dark = (tex > ROUGH_TEX) | (cv2.blur(gray, (9, 9)) < MIN_GROUND_BRIGHT)
    grass = agree & (guess == 0) & ~rough_or_dark
    # grass: fill small texture gaps. Hard surfaces: NO gap filling, so cars, vents and edges stay obstacles.
    grass = cv2.morphologyEx(grass.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    tex_fine = cv2.blur(np.sqrt(np.clip(cv2.blur(gray * gray, (5, 5)) - cv2.blur(gray, (5, 5)) ** 2, 0, None)), (3, 3))
    hard = agree & (guess == 1) & (tex_fine < HARD_TEX) if surfaces == "all" else np.zeros_like(grass)
    hard = cv2.erode(hard.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)   # keep a margin away from obstacles
    trusted = cv2.morphologyEx((grass | hard).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    m_per_px = 2 * alt_m * np.tan(np.radians(fov_deg / 2)) / w
    # the frame edge counts as an obstacle: we cannot see past it
    edt = distance_transform_edt(np.pad(trusted, 1, constant_values=False))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(edt)), edt.shape)
    clear_px = float(edt[y, x])
    clear_m = clear_px * m_per_px
    agree_pct = float(agree.mean())
    rec.update({"meters_per_pixel": round(float(m_per_px), 4), "agreement_pct": round(100 * agree_pct, 1),
                "trusted_pct": round(100 * float(trusted.mean()), 1),
                "rough_or_dark_pct": round(100 * float(rough_or_dark.mean()), 1)})
    rec["flags"] += ["slope unknown (video has no elevation data)", "obstacle heights unknown",
                     f"scale ASSUMED: altitude {alt_m} m, camera angle {fov_deg} deg",
                     "camera tilt unknown - view may be slanted"]
    if clear_m >= need_r_m:
        on_hard = bool(hard[y, x]) and not bool(grass[y, x])
        cap = HARD_SCORE_CAP if on_hard else SCORE_CAP
        score = min(cap, round(min(1.0, clear_m / (2 * need_r_m)) * agree_pct, 3))
        if not on_hard:
            rec["flags"].append("green area: could be WATER (algae pond), CROPS, mud or tall weeds - color cannot tell; a human must check")
        if on_hard:
            rec["flags"].append("flat hard surface: could be a roof, wall, road or water - check it and for people/cars")
        rec["status"] = "UNVERIFIED CANDIDATE"
        rec["site"] = {"x": int(x), "y": int(y), "clear_radius_m": round(clear_m, 2), "surface": "hard" if on_hard else "grass",
                       "clear_radius_px": round(clear_px, 1), "score": score,
                       "ground_guess": NAMES[int(guess[y, x])]}
    else:
        rec["flags"].append(f"no clear circle of {need_r_m} m radius found")
    return rec, (lab, cname, trusted)


def apply_vision(rec, bgr, classify):
    """Veto the candidate unless the vision check says grass / pavement / rooftop. Any error = veto."""
    site = rec["site"]
    if not site:
        return rec
    label, err = classify(bgr, site)
    rec["vision"] = {"label": label, "error": err}
    if err or label not in ("grass", "pavement", "rooftop"):
        rec["vetoed_site"] = site
        rec["site"] = None
        rec["status"] = "NO RECOMMENDATION"
        rec["flags"].insert(0, f"vision check could not confirm: {err}" if err
                            else f"vision check says this area is '{label}'")
    else:
        rec["flags"].append(f"vision check agrees: {label}")
    return rec


COLORS = {0: (60, 180, 75), 1: (200, 200, 200), 2: (40, 40, 200)}  # BGR


def annotate(bgr, rec, extra, scale=2):
    img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    if extra is not None:
        lab, cname, trusted = extra
        tint = np.zeros_like(img)
        big = cv2.resize(trusted.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        tint[big] = (60, 180, 75)
        if rec["site"] and rec["site"].get("surface") == "hard":
            tint[big] = (200, 140, 40)
        img = cv2.addWeighted(img, 1.0, tint, 0.25, 0)
    v = rec.get("vetoed_site")
    if v:
        c = (int(v["x"] * scale), int(v["y"] * scale))
        cv2.circle(img, c, max(3, int(v["clear_radius_px"] * scale)), (60, 60, 255), 2)
        cv2.putText(img, f"VETOED: {rec['vision']['label']}" if not rec['vision']['error'] else "VETOED: could not verify",
                    (max(0, c[0] - 70), c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 255), 2, cv2.LINE_AA)
    s = rec["site"]
    if s:
        c = (int(s["x"] * scale), int(s["y"] * scale))
        cv2.circle(img, c, max(3, int(s["clear_radius_px"] * scale)), (0, 215, 255), 2)
        cv2.circle(img, c, 4, (0, 215, 255), -1)
    bar = (0, 0, 160) if rec["status"] == "NO RECOMMENDATION" else (0, 120, 200)
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), bar, -1)
    cv2.putText(img, f"t={rec['t_s']}s  {rec['status']}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, img.shape[0] - 22), (img.shape[1], img.shape[0]), (0, 0, 120), -1)
    cv2.putText(img, "PROTOTYPE - NOT FOR OPERATIONAL USE - human decides", (6, img.shape[0] - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    why = "; ".join(rec["flags"][:1])
    if why and rec["status"] == "NO RECOMMENDATION":
        cv2.putText(img, why, (6, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--alt", type=float, default=10.0, help="approx height above ground in meters (you type this in)")
    ap.add_argument("--fov", type=float, default=90.0, help="ASSUMED camera angle of view in degrees")
    ap.add_argument("--radius", type=float, default=1.0, help="clear circle radius needed, meters (toy drone default)")
    ap.add_argument("--step", type=float, default=2.0, help="seconds between analyzed frames")
    ap.add_argument("--surfaces", choices=["all", "grass"], default="all",
                    help="all = grass + smooth flat hard surfaces (default); grass = grass only (stricter)")
    ap.add_argument("--vision", choices=["on", "off"], default="on",
                    help="on = Gemini vision must confirm each site (any failure = no recommendation); off = offline test only")
    ap.add_argument("--out", default="video_out")
    a = ap.parse_args(argv)
    if not (0.3 <= a.alt <= 500 and 20 <= a.fov <= 170 and 0.1 <= a.radius <= 50 and 0.2 <= a.step <= 30):
        raise SystemExit("Input out of allowed range (alt 0.3-500 m, fov 20-170, radius 0.1-50 m, step 0.2-30 s).")
    os.makedirs(a.out, exist_ok=True)
    frames, fps, total = read_frames(a.video, a.step)
    good = [(t, f) for t, f in frames if not quality(f)[2]]
    if len(good) < 2:
        raise SystemExit("Not enough usable frames (too dark or too blurry). Reshoot per the checklist.")
    km = fit_clusters(good)
    recs, tiles = [], []
    for t, f in frames:
        rec, extra = analyze_frame(km, t, f, a.alt, a.fov, a.radius, a.surfaces)
        if a.vision == "on":
            from vision_check import classify_site
            rec = apply_vision(rec, f, classify_site)
        else:
            rec["flags"].append("vision check OFF - offline test only")
        recs.append(rec)
        img = annotate(f, rec, extra)
        cv2.imwrite(os.path.join(a.out, f"frame_{rec['t_s']:06.1f}.jpg"), img)
        tiles.append(cv2.resize(img, (480, int(img.shape[0] * 480 / img.shape[1]))))
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(os.path.join(a.out, "contact_sheet.jpg"), np.vstack(rows))
    n_ok = sum(r["status"] != "NO RECOMMENDATION" for r in recs)
    report = {"disclaimer": DISCLAIMER, "video": os.path.basename(a.video), "analyzed_frames": len(recs),
              "frames_with_candidate": n_ok, "frames_refused": len(recs) - n_ok,
              "settings": {"alt_m": a.alt, "fov_deg_assumed": a.fov, "required_radius_m": a.radius, "step_s": a.step},
              "frames": recs}
    with open(os.path.join(a.out, "report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(DISCLAIMER)
    print(f"{len(recs)} frames analyzed: {n_ok} with an unverified candidate, {len(recs) - n_ok} refused (safe default).")
    print(f"Open {os.path.join(a.out, 'contact_sheet.jpg')}")
    return report


if __name__ == "__main__":
    main()
