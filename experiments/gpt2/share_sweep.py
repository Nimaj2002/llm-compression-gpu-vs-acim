"""Does 'bits buy energy, tiles buy area' survive different converter assumptions?
Perplexities are MEASURED (combined csv) and independent of the converter-cost assumptions; only each config's COST changes.
Matched-quality rule: take pruned50/uniform8 (ppl P). Among DENSE configs with ppl <= P (at least as accurate), find the cheapest under each
assumption set and compare with pruned50/uniform8. (Mixes were optimised under the default parameters; here only re-costed.)
usage: python share_sweep.py [results/combined.csv]"""
import csv, json, os, sys
from dataclasses import replace
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cost_model as cmod, converter_model as cm
H = os.path.dirname(os.path.abspath(__file__)); D = cm.DEFAULT
src = sys.argv[1] if len(sys.argv) > 1 else f"{H}/results/combined.csv"
VARIANTS = {
    "default": D, "ADC share x0.5": D.with_adc_share(0.5), "ADC share x1.5": D.with_adc_share(1.5), "ADC share x0.25 (converters cheap)": D.with_adc_share(0.25),
    "power floor 0.05": replace(D, floor_p=0.05), "power floor 0.30": replace(D, floor_p=0.30), "area floor 0.6": replace(D, floor_a=0.6),
    "no time scaling (E ~ power)": replace(D, t_adc=0.0, t_dac=0.0),
    "optimistic converters (ADC 70% / DAC 20% power)": replace(D, p_adc=0.70, p_dac=0.20),
    "pessimistic converters (ADC 20% / DAC 5% power)": replace(D, p_adc=0.20, p_dac=0.05, a_adc=0.10, a_dac=0.03, t_adc=0.10, t_dac=0.05)}
rows = list(csv.DictReader(open(src)))
if "cfg" not in rows[0]:                                     # old CPU-run file: mixes come from the dense search
    mixes = {r["label"]: r["cfg"] for r in csv.DictReader(open(f"{H}/results/search_dense.csv"))}
    for r in rows: r["cfg"] = mixes.get(r["converters"]) or json.dumps({n: [int(r["converters"][-1])] * 2 for n in cmod.layers([3072] * 12)})
    for r in rows: r["ffn"] = 3072 if r["variant"] == "dense" else 1536
cfg = lambda r: {k: tuple(v) for k, v in json.loads(r["cfg"]).items()}
ref = [r for r in rows if r["variant"] == "pruned50" and r["converters"] == "uniform8"][0]; P = float(ref["ppl"])
dense_ok = [r for r in rows if r["variant"] == "dense" and float(r["ppl"]) <= P]
print(f"reference pruned50/uniform8: ppl {P}; dense configs at least as accurate: {[r['converters'] for r in dense_ok]}\n")
out = []; n_e = n_a = 0
print(f"{'converter assumption':50s} | energy: cheapest dense@ppl<=P vs pruned | area: cheapest dense vs pruned")
for vn, p in VARIANTS.items():
    e0 = cmod.analog_energy_mJ([3072] * 12, {}, p); a0 = cmod.analog_area_mm2([3072] * 12, {}, p)
    cost = lambda r: (cmod.analog_energy_mJ([int(r["ffn"])] * 12, cfg(r), p) / e0, cmod.analog_area_mm2([int(r["ffn"])] * 12, cfg(r), p) / a0)
    de = min(dense_ok, key=lambda r: cost(r)[0]); da = min(dense_ok, key=lambda r: cost(r)[1]); pe, pa = cost(ref)
    ce, ca = cost(de)[0], cost(da)[1]; n_e += ce < pe[0] if False else ce < pe; n_a += pa < ca
    print(f"{vn:50s} | {ce:.3f} ({de['converters']}) vs {pe:.3f} -> {'BITS win' if ce < pe else 'tiles win'} | {ca:.3f} ({da['converters']}) vs {pa:.3f} -> {'TILES win' if pa < ca else 'bits win'}")
    out.append(dict(params=vn, dense_best_energy=round(ce, 3), pruned_energy=round(pe, 3), dense_best_area=round(ca, 3), pruned_area=round(pa, 3)))
print(f"\nconverter mixes beat pruning on energy at >= quality: {n_e}/{len(VARIANTS)} assumption sets; pruning wins on area: {n_a}/{len(VARIANTS)}")
with open(f"{H}/results/share_sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
