"""DEV ONLY: write SIMULATED tiles + auto labels into a separate folder to test the labeling/training
pipeline end to end:   set LZF_DATA=data_fake  &&  py dev_fake_data.py
Labels here come from the generator's ground truth, so accuracy numbers from them are NOT real."""
import json, os, sys, zlib
import numpy as np
from synth import make_scene
DATA = os.getenv("LZF_DATA", "data_fake")
os.makedirs(os.path.join(DATA, "tiles"), exist_ok=True); os.makedirs(os.path.join(DATA, "labels"), exist_ok=True)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
for i in range(n):
    s = make_scene(500 + i); name = f"fake_{i:03d}"
    np.save(os.path.join(DATA, "tiles", name + ".npy"), s["img"])
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    pts = [[int(rng.integers(8, 592)), int(rng.integers(8, 592))] for _ in range(25)]
    json.dump([[y, x, int(s["truth"][y, x])] for y, x in pts], open(os.path.join(DATA, "labels", name + ".json"), "w"))
print("wrote", n, "fake tiles to", DATA)
