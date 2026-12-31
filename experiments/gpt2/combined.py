"""Fewer bits vs fewer tiles on ACIM: dense vs FFN-pruned GPT-2 (and a dense fine-tuned control), each at uniform converter precision
and with per-layer converter mixes from search.py. Quality: held-out WikiText-2 windows (simulator). Cost: cost_model (HARP-calibrated).
usage: python combined.py --pruned-ckpt results/ckpt_pruned1536.pt [--pruned-tag pruned50] [--control-ckpt results/ckpt_pruned3072.pt] [--dense-tag dense]
Each variant uses the mixes searched on ITS OWN model if a tag is given, else the dense mixes."""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, analog_sim as A, cost_model as cmod

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--pruned-ckpt", required=True); ap.add_argument("--ffn", type=int, default=1536)
ap.add_argument("--dense-tag", default="dense"); ap.add_argument("--pruned-tag"); ap.add_argument("--control-ckpt")
ap.add_argument("--val-windows", type=int, default=16); ap.add_argument("--val-start", type=int, default=8); a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
val = A.Data(a.val_windows, start=a.val_start)
MIXES = ("mix@0.0", "mix@0.02", "mix@0.05", "mix@0.1", "mix@0.2")

def cfgs_for(tag):
    c = {f"uniform{u}": {n: (u, u) for n in cmod.layers([3072] * 12)} for u in (8, 6)}
    for r in csv.DictReader(open(os.path.join(HERE, "results", f"search_{tag}.csv"))):
        if r["label"] in MIXES: c[r["label"]] = {k: tuple(v) for k, v in json.loads(r["cfg"]).items()}
    return c

variants = [("dense", None, 3072, a.dense_tag)]
if a.control_ckpt: variants.append(("dense_ft_control", a.control_ckpt, 3072, a.dense_tag))
variants.append(("pruned50", a.pruned_ckpt, a.ffn, a.pruned_tag or a.dense_tag))
rows = []; E0 = cmod.analog_energy_mJ([3072] * 12, {}); A0 = cmod.analog_area_mm2([3072] * 12, {})
for variant, ckpt, ffn, tag in variants:
    m, L = A.load_model(dev, ckpt); ideal = A.ppl(m, val, dev); print(variant, "ideal held-out ppl", round(ideal, 3), flush=True)
    for label, cfg in cfgs_for(tag).items():
        A.configure(L, {n: (d, ad) for n, (ad, d) in cfg.items()}); p = A.ppl(m, val, dev)
        e = cmod.analog_energy_mJ([ffn] * 12, cfg); ar = cmod.analog_area_mm2([ffn] * 12, cfg)
        rows.append(dict(variant=variant, converters=label, ppl=round(p, 3), ideal_ppl=round(ideal, 3), energy_mJ=round(e, 4), energy_vs_dense8=round(e / E0, 3),
                         area_mm2=round(ar, 1), area_vs_dense8=round(ar / A0, 3), tiles=sum(v["tiles"] for v in cmod.layers([ffn] * 12).values()),
                         ffn=ffn, cfg=json.dumps({k: list(v) for k, v in cfg.items()})))
        print({k: rows[-1][k] for k in rows[-1] if k != "cfg"}, flush=True)
    del m, L
out = os.path.join(HERE, "results", "combined.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for k, (key, lab) in enumerate((("energy_vs_dense8", "analog energy / dense 8-bit"), ("area_vs_dense8", "analog area / dense 8-bit"))):
    for variant, mk in (("dense", "o"), ("dense_ft_control", "^"), ("pruned50", "s")):
        for kind, ls in (("uniform", "--"), ("mix", "-")):
            pts = sorted((r["ppl"], r[key]) for r in rows if r["variant"] == variant and r["converters"].startswith(kind))
            if pts: ax[k].plot(*zip(*pts), ls, marker=mk, label=f"{variant} / {kind}")
    ax[k].set_xscale("log"); ax[k].set_xlabel("held-out perplexity (lower = better)"); ax[k].set_ylabel(lab); ax[k].grid(alpha=.3)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "combined.png"), dpi=150)
print("wrote", out)
