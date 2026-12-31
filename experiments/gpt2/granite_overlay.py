"""Converter-bits overlay for Granite on HARP (energy + area). Same model as cost_model.py (GPT-2), applied to the measured
full 40-block HARP runs (8-bit reference). Uniform ADC=DAC=n bits on every analog layer.
  analog energy(n) = E8 * (KAPPA * f_energy(n) + (1 - KAPPA))      KAPPA fitted on GPT-2 (share that scales with tile power x time)
  area(n)          = (area8 - tile_area8) + tile_area8 * f_area(n) tile_area8 = tiles/8 tiers * 1.5 mm2 ; rest = SRAM/PPU/links, unchanged
Latency is NOT rescaled (analog integration time is a small part of the Granite latency; HARP latency is flat across widths).
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import converter_model as cm, cost_model as cost
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "granite", "results", "harp", "harp_granite_all_successful.csv")
rows = [r for r in csv.DictReader(open(SRC)) if r["blocks"] == "40"]
out = []
for r in sorted(rows, key=lambda r: -int(r["ffn"])):
    E8, D, A8, T = float(r["analog_energy_mJ"]), float(r["digital_energy_mJ"]), float(r["area_mm2"]), float(r["acim_tiles_used"])
    ta8 = T / cost.TIERS * cost.TILE_AREA
    for n in (8, 6, 5, 4):
        f = cm.factors(n, n)
        e = E8 * (cost.KAPPA * f["energy"] + 1 - cost.KAPPA); a = (A8 - ta8) + ta8 * f["area"]
        out.append(dict(ffn=r["ffn"], bits=n, analog_energy_mJ=round(e, 2), total_energy_mJ=round(e + D, 2), area_mm2=round(a, 1),
                        analog_vs_dense8=None, area_vs_dense8=None, latency_ms=round(float(r["latency_ms"]), 1), tiles=int(T)))
d = [o for o in out if o["ffn"] == "8192" and o["bits"] == 8][0]
for o in out:
    o["analog_vs_dense8"] = round(o["analog_energy_mJ"] / d["analog_energy_mJ"], 3); o["area_vs_dense8"] = round(o["area_mm2"] / d["area_mm2"], 3)
with open(os.path.join(HERE, "results", "granite_overlay.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
# ---- digital outlier channels (split): fraction `frac` of every linear layer's MACs runs on a digital MAC unit instead of the tiles.
# Extra energy = frac * E8_analog(width) * R, where R = (digital MAC energy) / (analog MAC energy at 8-bit). R is an ASSUMPTION
# (typical digital-vs-analog MAC gap is 10-100x), so three values are reported. The tiles keep the outlier weights (area unchanged);
# the extra SRAM for the duplicated 1% of weights and the extra latency are ignored.
FRAC = 0.01
ol = []
for r in sorted(rows, key=lambda r: -int(r["ffn"])):
    E8, D = float(r["analog_energy_mJ"]), float(r["digital_energy_mJ"])
    for o in [o for o in out if o["ffn"] == r["ffn"] and o["bits"] in (8, 6)]:
        for R in (10, 30, 100):
            extra = FRAC * E8 * R
            ol.append(dict(ffn=o["ffn"], bits=o["bits"], frac=FRAC, R=R, analog_plus_digital_outlier_mJ=round(o["analog_energy_mJ"] + extra, 2),
                           outlier_extra_mJ=round(extra, 2), total_mJ=round(o["total_energy_mJ"] + extra, 2), area_mm2=o["area_mm2"]))
with open(os.path.join(HERE, "results", "granite_overlay_outlier.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(ol[0])); w.writeheader(); w.writerows(ol)
print("KAPPA", round(cost.KAPPA, 4))
print("--- outlier overlay"); [print(o) for o in ol]
for o in out: print(o)
