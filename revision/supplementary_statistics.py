"""Efficiency statistics of the representative geometry under less idealized conditions (Supplementary Figs. S1-S3 and
Table S2 of the revised manuscript), from the field of the representative geometry in source_data/.

  tilt          receiver normal tilted by theta from the local field of the selected mode (coupling ~ cos(theta))
  fixed load    one load resistance R_L for all positions and both modes: efficiency x a / ((1 + a)(1 + a + x)),
                a = R_L / R_2, x = k^2 Q_1 Q_2 (reduces to the maximum achievable efficiency for a = sqrt(1 + x))
  capacitor Q   modal Q recomputed for an effective capacitor quality factor Q_cap (conductor-limited Q kept)
  voltage       peak capacitor-bank voltage per delivered watt (efficiency-maximizing load, better mode)

Region: receiver-accessible volume (|x|, |y| <= 2.3 m, |z| <= 1.0 m). Compares the results with the stored source data.
Usage: python supplementary_statistics.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from pw_qscr_analysis.efficiency import compute_spatial_gmax  # noqa: E402

SD = HERE / "source_data"
L_RX, Q_RX, A_RX, N_RX = 13.6e-6, 340.0, 0.165**2, 6
C_SLOT, QC0, V_RATED, C_PART, N_PAR = 11e-9, 2000.0, 250.0, 100e-12, 110
d = np.load(SD / "representative_field.npy")  # x, y, z, then for SH and PI: |H|, Re/Im of Hx, Hy, Hz
modes = json.loads((SD / "representative_modes.json").read_text())
x, y, z = d[:, 0], d[:, 1], d[:, 2]
reg = (np.abs(x) <= 2.3 + 1e-6) & (np.abs(y) <= 2.3 + 1e-6) & (np.abs(z) <= 1.0 + 1e-6)


def st(v):
    v = 100 * np.asarray(v)
    return {"min": round(float(v.min()), 1), "p10": round(float(np.percentile(v, 10)), 1), "median": round(float(np.median(v)), 1)}


def gmax(k, Q=None):
    m = modes[k]
    return compute_spatial_gmax(d[:, 3 + 7 * k], 2 * np.pi * m["freq_Hz"], 2 * m["Wm_J"], m["Q"] if Q is None else Q, Q_RX, A_RX, L_RX, N_RX, 1.0)


def x_of(g):
    return ((1 + g) / (1 - g)) ** 2 - 1  # inverse of g = x / (1 + sqrt(1 + x))^2


g = [gmax(k) for k in range(2)]
xb = np.maximum(x_of(g[0]), x_of(g[1]))[reg]
eta = lambda v: v / (1 + np.sqrt(1 + v)) ** 2  # noqa: E731
res = {"tilt": [{"theta": t, **st(eta(xb * np.cos(np.radians(t)) ** 2))} for t in range(0, 80, 5)],
       "fixed_load": [{"a": float(a), **st(xb * a / ((1 + a) * (1 + a + xb)))} for a in np.round(np.arange(1.0, 8.01, 0.25), 2)],
       "load_optimal_at_each_position": st(eta(xb)), "fixed_load_maximizing_minimum": round(float(np.sqrt(1 + xb.min())), 2)}

w0 = 2 * np.pi * 1.3e6
qcond = [1 / (1 / m["Q"] - 1 / QC0) for m in modes]
res["conductor_limited_Q"] = {"SH": qcond[0], "PI": qcond[1]}
res["q_sweep"] = []
for qc in (5000, 3000, 2000, 1700, 1500, 1200, 1000, 700, 500):
    qm = [1 / (1 / q + 1 / qc) for q in qcond]
    dual = np.maximum(gmax(0, qm[0]), gmax(1, qm[1]))[reg]
    res["q_sweep"].append({"Q_cap": qc, "Q_SH": qm[0], "Q_PI": qm[1], "extra_series_resistance_mOhm_per_slot": 1e3 * (1 / (w0 * C_SLOT * qc) - 1 / (w0 * C_SLOT * QC0)),
                           "efficiency": st(dual)})

wper = []
for k in range(2):
    w = 2 * np.pi * modes[k]["freq_Hz"]
    xx = x_of(g[k])
    r = np.sqrt(1 + xx)
    wper.append((1 + r) ** 2 / (r * xx) * modes[k]["Q"] / w)  # stored energy per delivered watt
W = np.where(g[0] >= g[1], wper[0], wper[1])[reg]
v1 = np.sqrt(W / (4 * C_SLOT))  # peak voltage across each of the eight slot capacitances at 1 W delivered
res["bank_peak_voltage_at_1W"] = {**{k: v for k, v in zip(("min", "p10", "median"), (v1.min(), np.percentile(v1, 10), np.median(v1)))}, "max": float(v1.max())}
p = (V_RATED / v1) ** 2
res["delivered_power_at_250V_W"] = {"min": float(p.min()), "p10": float(np.percentile(p, 10)), "median": float(np.median(p))}
i_rms = V_RATED / np.sqrt(2) * w0 * C_PART
esr = 1 / (w0 * C_PART * QC0)
res["per_part_at_250V"] = {"I_rms_A": i_rms, "ESR_ohm_at_Q2000": esr, "dissipation_mW": 1e3 * i_rms**2 * esr, "bank_current_rms_A": i_rms * N_PAR, "bank_esr_mOhm": 1e3 * esr / N_PAR}

print("tilt 30/45/60 deg, minimum:", [r["min"] for r in res["tilt"] if r["theta"] in (30, 45, 60)])
print("fixed load maximizing the minimum: R_L/R_2 =", res["fixed_load_maximizing_minimum"], " per-position optimum:", res["load_optimal_at_each_position"])
print("capacitor Q sweep (Q_cap: min/P10/median):", {r["Q_cap"]: tuple(r["efficiency"].values()) for r in res["q_sweep"]})
print("delivered power at 250 V (least favorable / median position): %.1f / %.1f W" % (res["delivered_power_at_250V_W"]["min"], res["delivered_power_at_250V_W"]["median"]))

# check against the stored source data
ol = json.loads((SD / "orientation_and_load.json").read_text())
cb = json.loads((SD / "capacitor_bank.json").read_text())
ok = res["tilt"] == ol["tilt"] and res["fixed_load"] == ol["fixed_load"] and res["load_optimal_at_each_position"] == ol["load_optimal_at_each_position"] \
    and res["fixed_load_maximizing_minimum"] == ol["fixed_load_maximizing_minimum"]
ok2 = all(abs(a["efficiency"][k] - b["efficiency"][k]) < 0.05 for a, b in zip(res["q_sweep"], cb["q_sweep"]) for k in ("min", "p10", "median")) \
    and abs(res["delivered_power_at_250V_W"]["min"] - cb["delivered_power_at_250V_W"]["min"]) < 0.05
print("matches source_data:", ok and ok2)
