"""Stream the public geometry-sweep (or capacitor-sweep) H-field (split gzip) once and cache it as float32 .npy.
Usage: python build_cache.py CACHE_DIR [geometry_sweep|capacitor_sweep]
"""
import gzip
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO, OUT = Path(__file__).resolve().parents[1], Path(sys.argv[1])
WHICH = sys.argv[2] if len(sys.argv) > 2 else "geometry_sweep"
OUT.mkdir(parents=True, exist_ok=True)


class Concat(io.RawIOBase):
    def __init__(self, paths):
        self.files = [open(p, "rb") for p in paths]
        self.i = 0

    def readable(self):
        return True

    def readinto(self, b):
        while self.i < len(self.files):
            n = self.files[self.i].readinto(b)
            if n:
                return n
            self.i += 1
        return 0


t0 = time.time()
chunks = sorted((REPO / "assets" / WHICH).glob("hfield.csv.gz.*"))
f = io.TextIOWrapper(gzip.GzipFile(fileobj=io.BufferedReader(Concat(chunks), 1 << 22)), encoding="utf-8")
header, rows = None, []
for n, line in enumerate(f):
    if line.startswith("%"):
        header = line
        continue
    rows.append(np.array(line.split(","), dtype=np.float32))
    if len(rows) % 20000 == 0:
        print(len(rows), f"{time.time()-t0:.0f}s", flush=True)
data = np.stack(rows)
if WHICH == "geometry_sweep":
    pat = re.compile(r"emw\.normH \(A/m\) @ lambda=(\d+),\s*p_ctr=([\d.]+),\s*p_cor=([\d.]+)")
    keys = [[float(m.group(2)), float(m.group(3)), int(m.group(1))] for m in pat.finditer(header)]
else:
    pat = re.compile(r"emw\.normH \(A/m\) @ lambda=(\d+),\s*c1=([\d.Ee\-+]+)")
    keys = [[float(m.group(2)), int(m.group(1))] for m in pat.finditer(header)]
print(data.shape, len(keys), header[:300])
np.save(OUT / f"{WHICH}_normH.npy", data)
(OUT / f"{WHICH}_keys.json").write_text(json.dumps(keys))
print(f"done {time.time()-t0:.0f}s")
