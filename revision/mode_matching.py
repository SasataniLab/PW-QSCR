"""Match the eigenvalue rows of the geometry sweep to the exported field columns and compute the efficiency statistics.

The eigenvalue table (assets/geometry_sweep/eigenvalues.csv) and the field export (hfield.csv) list the five
eigenmodes of each geometry in different orders for part of the sweep, so they are matched here by mode type
instead of by index:

  field columns (|H| only):  SH  |H(0,0,0)|/rms > 1.0       PI  zero at (0,0,0) and at (0,0,0.5)
                             AH  zero at the centre, non-zero at (0,0,0.5)
                             HD  the two remaining columns (degenerate pair)
  eigenvalue rows:           HD  the degenerate pair (closest relative spacing)   AH  the highest remaining row
                             PI / SH  the two remaining rows, assigned by distance to f_PI(p_cor) and f_SH(p_ctr):
                             the PI frequency depends on the wall-panel width only and the SH frequency on the
                             centre aperture only (references taken from rows where the assignment is unambiguous).

Efficiency: coupled-mode theory with the receiver oriented along the local field and the efficiency-maximizing load
(pw_qscr_analysis.compute_spatial_gmax), evaluated on the receiver-accessible volume (receiver centre at least
0.15 m from every surface: |x|, |y| <= 2.3 m, |z| <= 1.0 m).

Output (JSON, one record per geometry): frequencies, quality factors, stored energies and field-column indices of
the SH and PI modes, and the minimum / P10 / median / P90 efficiency (%) of SH, PI and dual-mode operation.
Prints Table 1 of the revised manuscript (p_ctr = p_cor = 0.6).

Usage: python mode_matching.py CACHE_DIR OUT.json [HALF_WIDTH]
       CACHE_DIR holds geometry_sweep_normH.npy / geometry_sweep_keys.json written by build_cache.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from pw_qscr_analysis.efficiency import compute_spatial_gmax  # noqa: E402
from pw_qscr_analysis.io import load_geometry_sweep  # noqa: E402

CACHE, OUTJ = Path(sys.argv[1]), Path(sys.argv[2])
HW = float(sys.argv[3]) if len(sys.argv) > 3 else 2.3
HZ = 1.0
L_RX, Q_RX, A_RX, N_RX = 13.6e-6, 340.0, 0.165**2, 6  # 6-turn, 165 mm square receiver coil

data = np.load(CACHE / "geometry_sweep_normH.npy")
keys = [tuple(k) for k in json.loads((CACHE / "geometry_sweep_keys.json").read_text())]
x, y, z = (data[:, i].astype(float) for i in range(3))
col = {(round(k[0], 3), round(k[1], 3), int(k[2])): 3 + i for i, k in enumerate(keys)}
normH = {k: data[:, c].astype(float) for k, c in col.items()}
df = load_geometry_sweep()
reg = (np.abs(x) <= HW + 1e-6) & (np.abs(y) <= HW + 1e-6) & (np.abs(z) <= HZ + 1e-6)
i0 = int(np.argmin(x**2 + y**2 + z**2))
i5 = int(np.argmin(x**2 + y**2 + (z - 0.5) ** 2))
P = sorted({k[0] for k in col})


def stats(v, with_max=False):
    v = 100 * v[reg]
    s = [float(v.min()), float(np.percentile(v, 10)), float(np.median(v)), float(np.percentile(v, 90))]
    return [round(t, 1) for t in s + ([float(v.max())] if with_max else [])]


def gmax(lam, row, pc, pr):
    return compute_spatial_gmax(normH[(pc, pr, lam)], 2 * np.pi * row["f"], 2 * row["Wm"], row["Q"], Q_RX, A_RX, L_RX, N_RX, 1.0)


# field-column types and eigenvalue rows of every geometry
geo = {}
for (pc, pr), grp in df.groupby(["p_ctr", "p_cor"]):
    pc, pr = round(pc, 3), round(pr, 3)
    rows = [{"f": float(r.frequency), "Q": float(r.quality_factor), "Wm": float(r.magnetic_energy)} for _, r in grp.iterrows()]
    cols = {}
    for lam in range(1, 6):
        h = normH[(pc, pr, lam)]
        rms = np.sqrt((h[reg] ** 2).mean())
        c0, c5 = h[i0] / rms, h[i5] / rms
        cols[lam] = "SH" if c0 > 1.0 else "HD" if c0 > 0.3 else "AH" if c5 > 0.2 else "PI"
    assert sorted(cols.values()) == ["AH", "HD", "HD", "PI", "SH"], (pc, pr, cols)
    geo[(pc, pr)] = (rows, cols)

# reference frequencies: f_PI(p_cor) from geometries with small centre apertures, where the PI mode is the lowest
fpi_ref = {pr: float(np.median([sorted(r["f"] for r in geo[(pc, pr)][0])[0] for pc in (0.3, 0.35, 0.4)])) for pr in P}
fsh_ref = {}
for pc in P:
    vals = []
    for pr in P:
        f = np.array(sorted(r["f"] for r in geo[(pc, pr)][0]))
        j = int(np.argmin(np.diff(f) / f[:-1]))
        s = [v for i, v in enumerate(f) if i not in (j, j + 1)][:2]
        vals.append(max(s, key=lambda v: abs(v - fpi_ref[pr])))
    fsh_ref[pc] = float(np.median(vals))

out = []
for (pc, pr), (rows, cols) in sorted(geo.items()):
    order = sorted(range(5), key=lambda i: rows[i]["f"])
    f = np.array([rows[i]["f"] for i in order])
    j = int(np.argmin(np.diff(f) / f[:-1]))
    singles = [i for i in order if i not in (order[j], order[j + 1])]
    a, b = singles[0], singles[1]  # singles[2] is the AH mode
    c1 = abs(rows[a]["f"] - fpi_ref[pr]) + abs(rows[b]["f"] - fsh_ref[pc])
    c2 = abs(rows[b]["f"] - fpi_ref[pr]) + abs(rows[a]["f"] - fsh_ref[pc])
    row = {"PI": rows[a], "SH": rows[b]} if c1 < c2 else {"SH": rows[a], "PI": rows[b]}
    lam = {t: l for l, t in cols.items() if t in ("SH", "PI")}
    e = {t: gmax(lam[t], row[t], pc, pr) for t in ("SH", "PI")}
    rep = abs(pc - 0.6) < 1e-6 and abs(pr - 0.6) < 1e-6
    rec = {"p_ctr": pc, "p_cor": pr}
    for t in ("SH", "PI"):
        rec.update({f"f_{t}": row[t]["f"], f"Q_{t}": row[t]["Q"], f"Wm_{t}": row[t]["Wm"], f"field_column_{t}": lam[t]})
    rec.update({"SH": stats(e["SH"], rep), "PI": stats(e["PI"], rep), "dual": stats(np.maximum(e["SH"], e["PI"]), rep)})
    out.append(rec)

OUTJ.write_text(json.dumps(out, indent=1))
r = [r for r in out if abs(r["p_ctr"] - 0.6) < 1e-6 and abs(r["p_cor"] - 0.6) < 1e-6][0]
print(f"region |x|,|y| <= {HW} m, |z| <= {HZ} m: {int(reg.sum())} grid points")
print("Table 1 (p_ctr = p_cor = 0.6): mode  min  P10  median  P90  max (%)")
for t, k in (("SH", "SH"), ("PI", "PI"), ("Dual", "dual")):
    print(f"  {t:4s}", "  ".join(f"{v:5.1f}" for v in r[k]))
d = [q["dual"][0] for q in out]
best = max(out, key=lambda q: q["dual"][0])
print(f"dual-mode minimum over the 81 geometries: {min(d)} to {max(d)}% (best at p_ctr {best['p_ctr']}, p_cor {best['p_cor']})")
print("written", OUTJ)
