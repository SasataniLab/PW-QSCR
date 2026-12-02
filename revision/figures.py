"""Figures of the revised manuscript and the Supplementary Information (receiver-accessible volume: |x|,|y| <= 2.3 m,
|z| <= 1.0 m).

Usage: python figures.py CACHE_DIR [names ...]      names: fig2 fig4 fig5 fig6 s1 s2 s3 s4 s5 s6 (default: all)
CACHE_DIR holds the geometry-sweep cache written by build_cache.py (needed for fig4 only). All other inputs are in
source_data/ (see README.md). Requires pdflatex (TeX Live) with the helvet and sansmath packages, and PyMuPDF.
Output: figures/Figure_*.pdf ; intermediate TikZ files and PNG previews in figures/build/
Panel (a) of Figure 2 is a drawing of the structure and is not generated here.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tikzplot import Ax, Fig  # noqa: E402

CACHE = Path(sys.argv[1])
S = HERE / "source_data"
WANT = sys.argv[2:] or ["fig2", "fig4", "fig5", "fig6", "s1", "s2", "s3", "s4", "s5", "s6"]
OUT = HERE / "figures"
BUILD = OUT / "build"
REPO = HERE.parent
MU0 = 4e-7 * np.pi
L_RX, Q_RX, A_RX, N_RX = 13.6e-6, 340.0, 0.165**2, 6
HW, HZ = 2.3, 1.0
NOTE = {}


def xopt(normH, f, Wm, Q):
    w = 2 * np.pi * f
    k = (np.sqrt(2) / 4) * (w * MU0 * normH * A_RX * N_RX / np.sqrt(L_RX * 2 * Wm))
    return 4 * Q * Q_RX * k**2 / w**2


def eta(x):
    return x / (1 + np.sqrt(1 + x)) ** 2


def jl(p):
    return json.loads(Path(p).read_text())


_pub = None


def public06():
    """public sweep data at p_ctr = p_cor = 0.6: x, y, z and efficiency of SH, PI (optimal angle)"""
    global _pub
    if _pub is None:
        data = np.load(CACHE / "geometry_sweep_normH.npy")
        keys = [tuple(k) for k in jl(CACHE / "geometry_sweep_keys.json")]
        col = {(round(k[0], 3), round(k[1], 3), int(k[2])): 3 + i for i, k in enumerate(keys)}
        r = [q for q in jl(S / "geometry_sweep_modes.json") if abs(q["p_ctr"] - 0.6) < 1e-6 and abs(q["p_cor"] - 0.6) < 1e-6][0]
        x, y, z = (data[:, i].astype(float) for i in range(3))
        e = [eta(xopt(data[:, col[(0.6, 0.6, r[f"field_column_{m}"])]].astype(float), r[f"f_{m}"], r[f"Wm_{m}"], r[f"Q_{m}"])) for m in ("SH", "PI")]
        _pub = (x, y, z, 100 * e[0], 100 * e[1])
    return _pub


def grid2d(u, v, val):
    uu, vv = np.unique(np.round(u, 3)), np.unique(np.round(v, 3))
    g = np.full((len(vv), len(uu)), np.nan)
    g[np.searchsorted(vv, np.round(v, 3)), np.searchsorted(uu, np.round(u, 3))] = val
    return uu, vv, g


BLUE, RED = "blue", "red"
PCT = [0.3, 0.4, 0.5, 0.6, 0.7]
PAL = ["blue", "orange", "green", "red", "purple"]


# --------------------------------------------------------------------------------------------- Figure 2
def fig2():
    W, H = 510.24, 308.37
    f = Fig(W, H, "Figure_2", BUILD)
    # (b) capacitance sweep at 0.6 / 0.6
    pts = {r["C_nF"]: (r["f_SH_Hz"] / 1e6, r["f_PI_Hz"] / 1e6) for r in jl(S / "capacitance_sweep.json")}
    cs = sorted(pts)
    NOTE["fig2b"] = {c: [round(v, 4) for v in pts[c]] for c in cs}
    f.label(250, H - 11, "b")
    a = Ax(f, 292, H - 120, 108, 98, (9.9, 12.1), (1.20, 1.44), [10, 11, 12], [1.2, 1.3, 1.4], "Capacitance (nF)", "Frequency (MHz)",
           yfmt=lambda v: f"{v:.1f}", xminor=[10.5, 11.5], yminor=[1.25, 1.35])
    a.plot(cs, [pts[c][0] for c in cs], BLUE, 1.2)
    a.plot(cs, [pts[c][1] for c in cs], RED, 1.2)
    a.frame()
    f.text(float(a.X(11.25)), float(a.Y(pts[11.0][1])) + 16, "PI mode", color=RED)
    f.text(float(a.X(10.7)), float(a.Y(pts[11.0][0])) - 6, "SH mode", color=BLUE)
    # (c), (d) geometry sweep with the eigenvalue rows paired to the right field columns
    pf = {(round(r["p_ctr"], 2), round(r["p_cor"], 2)): r for r in jl(S / "geometry_sweep_modes.json")}
    f.label(82, H - 163, "c")
    f.label(255, H - 163, "d")
    fa = Ax(f, 118, 36, 110, 104, (0.28, 0.72), (0.95, 1.95), [0.3, 0.4, 0.5, 0.6, 0.7], [1.0, 1.25, 1.5, 1.75], "$p_{\\mathrm{cor}}$",
            "Frequency (MHz)", xfmt=lambda v: f"{v:.1f}" if round(v * 10) % 2 == 0 else "", yfmt=lambda v: f"{v:.2f}",
            xminor=[0.35, 0.45, 0.55, 0.65])
    qa = Ax(f, 289, 36, 110, 104, (0.28, 0.72), (1000, 1750), [0.3, 0.4, 0.5, 0.6, 0.7], [1200, 1400, 1600], "$p_{\\mathrm{cor}}$",
            "Quality factor", xfmt=lambda v: f"{v:.1f}" if round(v * 10) % 2 == 0 else "", yfmt=lambda v: f"{v:.0f}",
            xminor=[0.35, 0.45, 0.55, 0.65], yminor=[1100, 1300, 1500, 1700])
    fa.ylabel_off = qa.ylabel_off = 27
    allf, allq = [], []
    for mode, mk, dash in (("SH", "o", None), ("PI", "s", "2.5pt 1.5pt")):
        for pc, colr in zip(PCT, PAL):
            fs = [pf[(pc, pr)][f"f_{mode}"] / 1e6 for pr in PCT]
            qs = [pf[(pc, pr)][f"Q_{mode}"] for pr in PCT]
            allf += fs
            allq += qs
            fa.plot(PCT, fs, colr, 1.0, dash, mk, 2.0)
            qa.plot(PCT, qs, colr, 1.0, dash, mk, 2.0)
    NOTE["fig2cd"] = {"f range MHz": [round(min(allf), 3), round(max(allf), 3)], "Q range": [round(min(allq)), round(max(allq))]}
    fa.frame()
    qa.frame()
    f.text(422, H - 160, "SH mode", anchor="west")
    f.legend(420, H - 172, [(dict(color=c, marker="o", msize=2.0), f"$p_{{\\mathrm{{ctr}}}}$ = {p:.1f}") for p, c in zip(PCT, PAL)], dy=10.2, size=7.5, sample=14)
    f.text(422, H - 225, "PI mode", anchor="west")
    f.legend(420, H - 237, [(dict(color=c, marker="s", msize=2.0, dash="2.5pt 1.5pt"), f"$p_{{\\mathrm{{ctr}}}}$ = {p:.1f}") for p, c in zip(PCT, PAL)], dy=10.2, size=7.5, sample=14)
    f.save(OUT)


# --------------------------------------------------------------------------------------------- Figure 4
def fig4():
    x, y, z, esh, epi = public06()
    W, H = 510.24, 264.69
    f = Fig(W, H, "Figure_4", BUILD)
    dual = np.maximum(esh, epi)
    m0 = (np.abs(z) < 0.05) & (np.abs(x) <= HW + 1e-6) & (np.abs(y) <= HW + 1e-6)
    m1 = (np.abs(x) < 0.05) & (y >= -1e-6) & (y <= HW + 1e-6) & (np.abs(z) <= HZ + 1e-6)
    xs = [84, 211, 338]
    sc0 = 90 / 4.7
    sc1 = 90 / 2.4
    for i, (name, val, let0, let1) in enumerate((("SH mode", esh, "a", "d"), ("PI mode", epi, "b", "e"), ("Dual-mode", dual, "c", "f"))):
        _, _, g = grid2d(x[m0], y[m0], val[m0])
        f.label(xs[i] - 21, H - 9, let0, f"{name} ($z$ = 0)")
        a = Ax(f, xs[i], H - 20 - 90, 90, 90, (-2.35, 2.35), (-2.35, 2.35), [-2, 0, 2], [-2, 0, 2], "$x$ (m)", "$y$ (m)",
               xfmt=lambda v: f"${v:g}$", yfmt=lambda v: f"${v:g}$", grid=False)
        a.ylabel_off = 15
        a.heat(g, (-2.35, 2.35, -2.35, 2.35), scale=8)
        a.frame()
        _, _, g1 = grid2d(y[m1], z[m1], val[m1])
        f.label(xs[i] - 21, H - 146, let1, f"{name} ($x$ = 0)")
        hgt = 2.1 * sc1
        b = Ax(f, xs[i], H - 156 - hgt, 90, hgt, (-0.05, 2.35), (-1.05, 1.05), [0, 1, 2], [-1, 0, 1], "$y$ (m)", "$z$ (m)",
               xfmt=lambda v: f"${v:g}$", yfmt=lambda v: f"${v:g}$", grid=False)
        b.ylabel_off = 15
        b.heat(g1, (-0.05, 2.35, -1.05, 1.05), scale=10)
        b.frame()
    f.colorbar(450, H - 172, 460, H - 88)
    NOTE["fig4"] = {"dual min on z=0": round(float(dual[m0].min()), 1), "dual min on x=0": round(float(dual[m1].min()), 1),
                    "grid z=0": int(m0.sum()), "grid x=0": int(m1.sum())}
    f.save(OUT)


# --------------------------------------------------------------------------------------------- Figure 5
def fig5():
    pf = jl(S / "geometry_sweep_modes.json")
    ps = sorted({round(r["p_ctr"], 2) for r in pf})
    by = {(round(r["p_ctr"], 2), round(r["p_cor"], 2)): r for r in pf}
    W, H = 518.74, 249.65
    f = Fig(W, H, "Figure_5", BUILD)
    xs, ytops, sz = [118, 195, 272, 349], [12, 87, 162], 62
    for j, t in enumerate(("Minimum", "P10", "Median", "P90")):
        f.text(xs[j] + sz / 2, H - 5, t)
    for i, (mode, lab) in enumerate((("SH", "SH mode"), ("PI", "PI mode"), ("dual", "Dual mode"))):
        yb = H - ytops[i] - sz
        f.text(68, yb + sz / 2, lab, rotate=90)
        f.line([(79, yb), (76, yb), (76, yb + sz), (79, yb + sz)], "black", 0.6)
        for j in range(4):
            g = np.array([[by[(pc, pr)][mode][j] for pr in ps] for pc in ps])
            a = Ax(f, xs[j], yb, sz, sz, (0.275, 0.725), (0.275, 0.725), [0.4, 0.6], [0.4, 0.6], "$p_{\\mathrm{cor}}$" if i == 2 else None,
                   "$p_{\\mathrm{ctr}}$" if j == 0 else None, xfmt=lambda v: f"{v:.1f}", yfmt=lambda v: f"{v:.1f}", grid=False,
                   xlabels=(i == 2), ylabels=(j == 0))
            a.ylabel_off = 18
            a.heat(g, (0.275, 0.725, 0.275, 0.725), scale=14)
            a.frame()
    f.colorbar(440, H - 224, 452, H - 12)
    d = [r["dual"][0] for r in pf]
    b = max(pf, key=lambda r: r["dual"][0])
    NOTE["fig5"] = {"dual min range": [min(d), max(d)], "best": [b["p_ctr"], b["p_cor"], b["dual"]], "0.6/0.6 dual": by[(0.6, 0.6)]["dual"]}
    f.save(OUT)


# --------------------------------------------------------------------------------------------- Figure 6
def fig6():
    x, y, z, esh, epi = public06()
    fw = [{"mode": r["mode"], "line": {"diagonal": "diag", "horizontal": "hor"}[r["line"]], "r": r["position_m"][0], "fw_eta_max": r["two_port_max_efficiency"]}
          for r in jl(S / "twoport_trajectories.json")]
    W, H = 518.74, 190.83
    f = Fig(W, H, "Figure_6", BUILD)
    z0 = np.abs(z) < 0.05
    specs = [("a", "Diagonal", "diag", z0 & (np.abs(x - y) < 0.05) & (x >= -1e-6) & (x <= HW + 1e-6), np.sqrt(2), (0, 3.4), [0, 1, 2, 3], "$r_1$ (m)", 52),
             ("b", "Horizontal", "hor", z0 & (np.abs(y) < 0.05) & (x >= -1e-6) & (x <= HW + 1e-6), 1.0, (0, 2.45), [0, 1, 2], "$r_2$ (m)", 218)]
    cnt = {}
    for let, title, key, m, sc, xlim, xt, xl, x0 in specs:
        f.label(x0 - 22, H - 13, let, title)
        a = Ax(f, x0, 30, 122, 132, xlim, (0, 100), xt, [0, 25, 50, 75, 100], xl, "Efficiency (\\%)",
               xminor=np.arange(0.5, xlim[1], 1.0), yminor=[12.5, 37.5, 62.5, 87.5])
        o = np.argsort(x[m])
        a.plot(x[m][o] * sc, epi[m][o], RED, 1.0, "3pt 1.5pt")
        a.plot(x[m][o] * sc, esh[m][o], BLUE, 1.0)
        for mode, colr, mk, ms in (("PI", RED, "o", 2.4), ("SH", BLUE, "x", 3.0)):
            pts = [(r["r"] * sc, r["fw_eta_max"]) for r in fw if r["mode"] == mode and r["line"] == key]
            cnt[(key, mode)] = len(pts)
            for px, pyv in pts:
                f.marker(float(a.X(px)), float(a.Y(pyv)), mk, colr, ms, 1.2)
        a.frame()
        lx = x0 + 122 - 62
        f.legend(lx, 30 + 132 - 9, [(dict(color=RED, dash="3pt 1.5pt"), "PI (CMT)"), (dict(color=BLUE), "SH (CMT)"),
                                    (dict(color=RED, marker="o", msize=2.4, line=False), "PI (2-port)"),
                                    (dict(color=BLUE, marker="x", msize=3.0, mlw=1.2, line=False), "SH (2-port)")],
                 dy=9.3, size=7.5, box=(lx - 4, 30 + 132 - 43, x0 + 122 - 3, 30 + 132 - 3), sample=13)
    # (c) 3-D positions near the crossover and the minimum, and the room corners
    T3 = jl(S / "twoport_3d.json")
    near = [(r["dual_cmt"], r["dual_two_port"]) for r in T3 if r["group"] in ("min", "sym", "cross")]
    corner = [(r["dual_cmt"], r["dual_two_port"]) for r in T3 if r["group"] == "extmin"]
    x0 = 394
    f.label(x0 - 24, H - 13, "c", "3-D positions")
    a = Ax(f, x0, 30, 110, 132, (44, 73), (44, 73), [45, 50, 55, 60, 65, 70], [45, 50, 55, 60, 65, 70], "CMT (\\%)", "Two-port (\\%)")
    a.plot([44, 73], [44, 73], "gray", 0.8, "2pt 1.5pt")
    for cx, cy in near:
        f.marker(float(a.X(cx)), float(a.Y(cy)), "o", "black", 2.2)
    for cx, cy in corner:
        f.marker(float(a.X(cx)), float(a.Y(cy)), "^", "orange", 2.6)
    a.frame()
    f.legend(x0 + 6, 30 + 132 - 9, [(dict(color="black", marker="o", line=False), "Near crossover"), (dict(color="black", line=False), "and minimum"),
                                    (dict(color="orange", marker="^", msize=2.6, line=False), "Domain corners")], dy=9.3, size=7.5, sample=8,
             box=(x0 + 3, 30 + 132 - 34, x0 + 76, 30 + 132 - 3))
    NOTE["fig6"] = {"two-port markers": {f"{k[0]} {k[1]}": v for k, v in cnt.items()}, "panel c near": len(near), "panel c corners": len(corner),
                    "near diff range": [round(min(b - a_ for a_, b in near), 1), round(max(b - a_ for a_, b in near), 1)],
                    "corner (cmt, two-port)": [[round(a_, 1), round(b, 1)] for a_, b in corner]}
    f.save(OUT)


# --------------------------------------------------------------------------------------------- supplementary
def ref_fields():
    d = np.load(S / "representative_field.npy")
    modes = [{"freq": m["freq_Hz"], "Wm": m["Wm_J"], "Q": m["Q"]} for m in jl(S / "representative_modes.json")]
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    m = (np.abs(x) <= HW + 1e-6) & (np.abs(y) <= HW + 1e-6) & (np.abs(z) <= HZ + 1e-6)
    X = np.stack([xopt(d[:, 3 + 7 * k], modes[k]["freq"], modes[k]["Wm"], modes[k]["Q"]) for k in range(2)], 0)[:, m]
    Re = np.stack([d[:, [4 + 7 * k, 6 + 7 * k, 8 + 7 * k]] for k in range(2)], 0)[:, m]
    Im = np.stack([d[:, [5 + 7 * k, 7 + 7 * k, 9 + 7 * k]] for k in range(2)], 0)[:, m]
    return X, Re, Im


def s1():
    fc = {"misalign": jl(S / "orientation_and_load.json")["tilt"]}
    W, H = 440, 190
    f = Fig(W, H, "Figure_S1", BUILD)
    f.label(18, H - 12, "a")
    th = [r["theta"] for r in fc["misalign"]]
    a = Ax(f, 48, 34, 150, 132, (0, 75), (0, 70), [0, 15, 30, 45, 60, 75], [0, 10, 20, 30, 40, 50, 60, 70],
           "Tilt from the local field (deg)", "Efficiency (\\%)")
    for key, colr, lab in (("median", "green", "Median"), ("p10", "orange", "P10"), ("min", "blue", "Minimum")):
        a.plot(th, [r[key] for r in fc["misalign"]], colr, 1.2)
    a.frame()
    f.legend(54, 34 + 34, [(dict(color="green"), "Median"), (dict(color="orange"), "P10"), (dict(color="blue"), "Minimum")], dy=10, sample=14)
    X, Re, Im = ref_fields()
    tot = (Re**2 + Im**2).sum(2)
    thr = np.arange(0, 80.01, 1.0)
    f.label(238, H - 12, "b")
    b = Ax(f, 270, 34, 150, 132, (0, 80), (0, 100), [0, 20, 40, 60, 80], [0, 25, 50, 75, 100], "Efficiency threshold (\\%)", "Volume fraction (\\%)")
    cur = {"opt": 100 * eta(X.max(0))}
    for ax_, nv in (("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1])):
        nv = np.array(nv, float)
        c2 = ((Re @ nv) ** 2 + (Im @ nv) ** 2) / tot
        cur[ax_] = 100 * eta((X * c2).max(0))
    sty = {"opt": ("black", None, "Optimal angle"), "x": ("blue", None, "Normal along $x$"), "y": ("orange", "3pt 1.5pt", "Normal along $y$"), "z": ("red", None, "Normal along $z$")}
    frac = {}
    for k, (colr, dash, lab) in sty.items():
        b.plot(thr, [100 * (cur[k] >= t).mean() for t in thr], colr, 1.2, dash)
        frac[k] = round(float(100 * (cur[k] >= 30).mean()), 1)
    b.frame()
    f.legend(276, 34 + 46, [(dict(color=c, dash=dsh), lab) for c, dsh, lab in sty.values()], dy=10, sample=14)
    NOTE["s1"] = {"tilt 30/45/60 min": [r["min"] for r in fc["misalign"] if r["theta"] in (30, 45, 60)], "volume fraction >= 30%": frac}
    f.save(OUT)


def s2():
    ol = jl(S / "orientation_and_load.json")
    fc = {"fixed_load": ol["fixed_load"], "fixed_load_opt": ol["load_optimal_at_each_position"], "a_worst": ol["fixed_load_maximizing_minimum"]}
    W, H = 260, 190
    f = Fig(W, H, "Figure_S2", BUILD)
    a = Ax(f, 48, 34, 190, 136, (1, 8), (25, 65), [1, 2, 3, 4, 5, 6, 7, 8], [25, 30, 35, 40, 45, 50, 55, 60, 65],
           "Load resistance / coil resistance, $R_{\\mathrm{L}}/R_2$", "Efficiency (\\%)")
    xs = [r["a"] for r in fc["fixed_load"]]
    for key, colr in (("median", "green"), ("p10", "orange"), ("min", "blue")):
        a.plot([1, 8], [fc["fixed_load_opt"][key]] * 2, colr, 0.8, "2pt 1.5pt")
        a.plot(xs, [r[key] for r in fc["fixed_load"]], colr, 1.2)
    aw = fc["a_worst"]
    row = min(fc["fixed_load"], key=lambda r: abs(r["a"] - aw))
    f.marker(float(a.X(aw)), float(a.Y(row["min"])), "o", "blue", 2.6)
    a.frame()
    f.legend(132, 34 + 44, [(dict(color="green"), "Median"), (dict(color="orange"), "P10"), (dict(color="blue"), "Minimum"),
                            (dict(color="gray", dash="2pt 1.5pt", lw=0.8), "Best load at each position")], dy=10, sample=14,
             box=(128, 34 + 5, 236, 34 + 50))
    NOTE["s2"] = {"R_L/R_2 at marker": aw, "nearest computed row": row, "per-position optimum": fc["fixed_load_opt"]}
    f.save(OUT)


def s3():
    cb = [dict(r, accessible=r["efficiency"]) for r in jl(S / "capacitor_bank.json")["q_sweep"]]
    rows = sorted(cb, key=lambda r: r["Q_cap"])
    rows = [r for r in rows if r["Q_cap"] <= 3000]
    W, H = 260, 190
    f = Fig(W, H, "Figure_S3", BUILD)
    a = Ax(f, 48, 34, 190, 136, (400, 3100), (20, 70), [500, 1000, 1500, 2000, 2500, 3000], [20, 30, 40, 50, 60, 70],
           "Effective quality factor of the capacitor bank", "Efficiency (\\%)")
    q = [r["Q_cap"] for r in rows]
    for key, colr in (("median", "green"), ("p10", "orange"), ("min", "blue")):
        a.plot(q, [r["accessible"][key] for r in rows], colr, 1.2, None, "o", 1.8)
    a.plot([2000, 2000], [20, 70], "gray", 0.8, "2pt 1.5pt")
    a.frame()
    f.legend(170, 34 + 36, [(dict(color="green", marker="o", msize=1.8), "Median"), (dict(color="orange", marker="o", msize=1.8), "P10"),
                            (dict(color="blue", marker="o", msize=1.8), "Minimum")], dy=10, sample=14)
    NOTE["s3"] = {r["Q_cap"]: [round(r["accessible"][k], 1) for k in ("min", "p10", "median")] for r in rows}
    f.save(OUT)


NEAR_COIL = ("coil01", "coil03")  # positions 0.35 m and 0.52 m from a drive coil; not part of the validation set


def s4():
    pts = []
    for r in jl(S / "twoport_3d.json"):
        if not r["in_validation_set"]:
            continue
        for m in ("SH", "PI"):
            if "two_port" in r[m]:
                pts.append((r["tag"], m, r[m]["cmt"], r[m]["two_port"], r[m]["cmt_with_drive_coil"]))
    W, H = 250, 216
    f = Fig(W, H, "Figure_S4", BUILD)
    a = Ax(f, 52, 34, 170, 170, (0, 80), (0, 80), [0, 20, 40, 60, 80], [0, 20, 40, 60, 80], "CMT (\\%)", "Two-port (\\%)")
    a.plot([0, 80], [0, 80], "gray", 0.8, "2pt 1.5pt")
    for tag, m, c, fwv, _ in pts:
        mk, colr = ("x", BLUE) if m == "SH" else ("o", RED)
        f.marker(float(a.X(c)), float(a.Y(fwv)), mk, colr, 2.4 if mk == "x" else 2.0, 1.0)
    a.frame()
    leg = [(dict(color=BLUE, marker="x", msize=2.4, line=False), "SH excitation"), (dict(color=RED, marker="o", msize=2.0, line=False), "PI excitation")]
    f.legend(58, 34 + 170 - 10, leg, dy=10, sample=8)
    d = np.array([fwv - c for _, _, c, fwv, _ in pts])
    dd = np.array([fwv - cd for _, _, _, fwv, cd in pts])
    NOTE["s4"] = {"runs": len(pts), "positions": len({q[0] for q in pts}), "two-port minus CMT": {"mean": round(float(d.mean()), 2), "sd": round(float(d.std()), 2),
                  "min": round(float(d.min()), 2), "max": round(float(d.max()), 2)},
                  "two-port minus CMT with the drive coil as a third resonator": {"mean": round(float(dd.mean()), 2), "sd": round(float(dd.std()), 2)}}
    f.save(OUT)


def s5():
    PO = {k: {"pooled": v["pooled_min_p10_median"]} for k, v in jl(S / "perturbations.json").items()}
    cab = dict(zip(("min", "p10", "median"), PO["cabinet"]["pooled"]))
    rows = [("Baseline", PO["ref"]["pooled"], 0),
            ("Capacitance error per slot $\\pm$1\\%", PO["tol01"]["pooled"], 1), ("$\\pm$2\\%", PO["tol02"]["pooled"], 1),
            ("$\\pm$5\\%", PO["tol05"]["pooled"], 1), ("All capacitances $+$5\\%", PO["cshift05"]["pooled"], 1),
            ("Human-body phantom", PO["phantom"]["pooled"], 2), ("Metal cabinet", (cab["min"], cab["p10"], cab["median"]), 2),
            ("Dimensional errors, none (same model)", PO["ctrl"]["pooled"], 3), ("$\\pm$10 mm", PO["d10"]["pooled"], 3),
            ("$\\pm$30 mm", PO["d30"]["pooled"], 3)]
    W, rowh = 440, 12.5
    H = 46 + rowh * len(rows) + 8 * 3
    f = Fig(W, H, "Figure_S5", BUILD)
    a = Ax(f, 176, 34, 240, H - 46, (30, 65), (0, 1), [30, 35, 40, 45, 50, 55, 60, 65], [], "Efficiency (\\%)", None)
    yy, last = H - 12 - 6, 0
    for lab, (mn, p10, med), grp in rows:
        if grp != last:
            yy -= 8
            last = grp
        f.text(170, yy, lab, anchor="east", size=7.5)
        f.line([(float(a.X(mn)), yy), (float(a.X(med)), yy)], "gray", 0.6)
        f.marker(float(a.X(mn)), yy, "o", "blue", 2.2)
        f.marker(float(a.X(p10)), yy, "|", "orange", 3.2, 1.4)
        f.marker(float(a.X(med)), yy, "oo", "green", 2.2, 1.0)
        yy -= rowh
    a.frame()
    f.legend(182, 34 + 34, [(dict(color="blue", marker="o", line=False), "Minimum"), (dict(color="orange", marker="|", msize=3.2, mlw=1.4, line=False), "P10"),
                            (dict(color="green", marker="oo", line=False), "Median")], dy=10, sample=8, box=(178, 34 + 5, 236, 34 + 40))
    NOTE["s5"] = {lab: [round(v, 2) for v in vals] for lab, vals, _ in rows}
    f.save(OUT)


def s6():
    ex = jl(S / "exposure.json")
    aux = ex["reference_level_W"]
    wba = min(v["whole_body_SAR"] for v in ex["basic_restriction_W"].values())
    p10g = min(v["SAR_10g"] for v in ex["basic_restriction_W"].values())
    rows = [("Reference level, whole body", aux["whole_body"]["min"], "gray"), ("Reference level, local", aux["local"]["min"], "gray"),
            ("SAR, whole-body average", wba, "blue"), ("SAR, 10 g average", p10g, "blue")]
    W, top = 400, 34 + 16 * len(rows) + 4
    H = top + 12
    f = Fig(W, H, "Figure_S6", BUILD)
    a = Ax(f, 150, 34, 215, top - 34, (1, 10000), (0, 1), [], [], "Delivered power at which the limit is reached (W)", None)

    def X(v):
        return 150 + np.log10(v) / 4 * 215
    for e in range(5):
        f.line([(X(10**e), 34), (X(10**e), top)], "grid", 0.4)
        f.line([(X(10**e), 34), (X(10**e), 31.5)], "black", 0.6)
        f.text(X(10**e), 29.5, f"$10^{e}$" if e else "1", anchor="north")
        if e < 4:
            for k in range(2, 10):
                f.line([(X(k * 10**e), 34), (X(k * 10**e), top)], "minor", 0.3)
    for i, (lab, v, colr) in enumerate(rows):
        yy = top - 9 - i * 16
        f.rect(150, yy - 5, X(v), yy + 5, fill=colr)
        f.text(144, yy, lab, anchor="east")
        f.text(X(v) + 4, yy, f"{v:,.0f} W" if v >= 100 else f"{v:.1f} W" if v < 10 else f"{v:.0f} W", anchor="west")
    f.rect(150, 34, 365, top, draw="black", lw=0.6)
    f.text(150 + 215 / 2, 34 - 16, "Delivered power at which the limit is reached (W)", anchor="north")
    NOTE["s6"] = {lab: round(v, 1) for lab, v, _ in rows}
    f.save(OUT)


FUN = {"fig2": fig2, "fig4": fig4, "fig5": fig5, "fig6": fig6, "s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5, "s6": s6}
for n in WANT:
    FUN[n]()
(BUILD / "notes.json").write_text(json.dumps({**(json.loads((BUILD / "notes.json").read_text()) if (BUILD / "notes.json").exists() else {}),
                                              **{k: v for k, v in NOTE.items()}}, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
print(json.dumps(NOTE, default=str, ensure_ascii=False)[:3000])
