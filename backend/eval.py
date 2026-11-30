"""Accuracy report. Runs on SIMULATED labeled scenes by default (circular-ish: the
generator and classifier share assumptions). For the hackathon, ALSO hand-label ~100
real NAIP tiles and point load_real() at them - report those numbers as the headline."""
import sys, numpy as np
from synth import make_scene, GRASS, PAVE, RES_M
from segment import segment
from scoring import find_candidates, slope_deg, REQUIRED_RADIUS_M, MAX_SLOPE_DEG


def run(seeds=range(100, 130)):
    tp = fp = fn = 0; cand_total = cand_safe = 0
    for s_ in seeds:
        s = make_scene(s_); pred, conf = segment(s["img"])
        sl = slope_deg(s["dem"])
        true_l = np.isin(s["truth"], [GRASS, PAVE]) & (sl <= MAX_SLOPE_DEG)
        pred_l = np.isin(pred, [GRASS, PAVE]) & (sl <= MAX_SLOPE_DEG)
        tp += (true_l & pred_l).sum(); fp += (~true_l & pred_l).sum(); fn += (true_l & ~pred_l).sum()
        cands = find_candidates(pred, conf, s["dem"], s["height"], {"imagery_date": "2026-01-01"},
                                wind={"speed_kt": 5, "from_deg": 90, "observed_at": ""}, max_n=12)
        yy, xx = np.mgrid[0:600, 0:600]
        for c in cands:
            y, x = c["cell"]; m = (yy - y) ** 2 + (xx - x) ** 2 <= (REQUIRED_RADIUS_M / RES_M) ** 2
            cand_total += 1; cand_safe += bool(true_l[m].all())
    print(f"scenes={len(list(seeds))} (SIMULATED)")
    print(f"landable-pixel precision={tp/(tp+fp):.3f} recall={tp/(tp+fn):.3f}")
    print(f"candidate pads truly safe (full {REQUIRED_RADIUS_M} m circle): {cand_safe}/{cand_total} = {cand_safe/cand_total:.3f}")


if __name__ == "__main__":
    run()
