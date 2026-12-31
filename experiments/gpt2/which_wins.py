"""Which Granite configuration uses the least analog+digital energy, as the two unmeasured hardware numbers vary?
x = ADC share of 8-bit tile power, y = R = energy of a digital MAC / energy of an 8-bit analog MAC.
Only configurations with MEASURED perplexity at or below a quality limit compete. Same energy model as granite_overlay.py:
  E = E8(width) * (KAPPA * f_energy(bits) + 1 - KAPPA) + frac * E8(width) * R
"""
import csv, math, os, sys
from dataclasses import replace
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.colors import ListedColormap
import converter_model as cm, cost_model as cost

HERE = os.path.dirname(os.path.abspath(__file__))
G = os.path.join(HERE, "..", "..", "granite", "results")
hw = {int(r["ffn"]): float(r["analog_energy_mJ"]) for r in csv.DictReader(open(os.path.join(G, "harp", "harp_granite_all_successful.csv"))) if r["blocks"] == "40"}
ppl = []
for r in csv.DictReader(open(os.path.join(G, "granite_converter_outlier.csv"))):
    p = float(r["ppl"])
    if r["method"] != "ideal" and math.isfinite(p):
        ppl.append((int(r["ffn"]), int(r["bits"]), float(r["frac"]), p, ""))
for r in csv.DictReader(open(os.path.join(G, "alloc_ppl.csv"))):            # notebook 10: uniform and per-layer allocation
    p = float(r["ppl"])
    if math.isfinite(p):
        ppl.append((8192 if r["variant"] == "dense" else 4096, int(r["bits"]), float(r["mac_frac"]), p, ", per-layer" if r["method"] == "per_layer" else ""))


def energy(ffn, bits, frac, share, R):
    p = cm.DEFAULT.with_adc_share(share / cm.DEFAULT.p_adc)
    return hw[ffn] * (cost.KAPPA * cm.factors(bits, bits, p)["energy"] + 1 - cost.KAPPA) + frac * hw[ffn] * R


def name(c):
    ffn, bits, frac, p, how = c
    return f"{'pruned' if ffn == 4096 else 'dense'}, {bits}-bit, {100 * frac:.2g}% digital{how} (ppl {p:.1f})"


shares, Rs = np.linspace(0.1, 0.8, 141), np.logspace(0, math.log10(300), 160)
LIMITS = (17.0, 19.0, 23.0)
win = {}
for lim in LIMITS:
    ok = [c for c in ppl if c[3] <= lim]
    win[lim] = [[min(ok, key=lambda c: energy(*c[:3], s, R)) for s in shares] for R in Rs]
used = sorted({c for g in win.values() for row in g for c in row})
colors = plt.get_cmap("tab10")(range(len(used)))
fig, ax = plt.subplots(1, len(LIMITS), figsize=(13, 4.4), sharey=True)
for a, lim in zip(ax, LIMITS):
    z = np.array([[used.index(c) for c in row] for row in win[lim]])
    a.pcolormesh(shares, Rs, z, cmap=ListedColormap(colors), vmin=-0.5, vmax=len(used) - 0.5, shading="auto")
    a.plot(0.5, 30, "k+", ms=10)
    a.set_yscale("log"); a.set_title(f"perplexity limit {lim:g}"); a.set_xlabel("ADC share of tile power")
ax[0].set_ylabel("R (digital MAC / analog MAC energy)")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colors[i]) for i in range(len(used))], labels=[name(c) for c in used],
           loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig(os.path.join(HERE, "results", "which_wins.png"), dpi=170)

base = energy(8192, 8, 0.0, 0.5, 0)
print("break-even R against dense 8-bit plain (ADC share 0.5):")
for c in sorted(ppl, key=lambda c: c[3]):
    saving = base - energy(*c[:3], 0.5, 0)
    if c[3] <= 23 and saving > 0:
        print(f"  {name(c):48s}", "no digital cost" if c[2] == 0 else f"R < {saving / (c[2] * hw[c[0]]):.0f}")
for lim in LIMITS:
    print(f"limit {lim}: winner at share 0.5, R 30 ->", name(min((c for c in ppl if c[3] <= lim), key=lambda c: energy(*c[:3], 0.5, 30))))
