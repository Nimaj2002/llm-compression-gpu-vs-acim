"""Figure for the converter controls: (a) damage at 6 bits, uniform vs per-layer; (b) the layer that drives it.
Reads results/controls_A and results/controls_B. Run: uv run --with matplotlib python plot_controls.py
"""
import csv, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
rows = lambda f: [r for d in ("controls_A", "controls_B") for r in csv.DictReader(open(os.path.join(R, d, f)))]
NAMES = {"dense": "Granite dense", "dense_lora": "Granite dense + LoRA", "p4096_nolora": "Granite 4096, no LoRA",
         "p4096_lora": "Granite 4096 + LoRA", "p4096_lora_seed1": "Granite 4096 + LoRA, seed 2",
         "p6144_lora": "Granite 6144 + LoRA", "smol_dense": "SmolLM2 dense", "smol_dense_lora": "SmolLM2 dense + LoRA",
         "smol_half_nolora": "SmolLM2 half, no LoRA", "smol_half_lora": "SmolLM2 half + LoRA"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID})

ppl = {(r["variant"], r["method"]): float(r["rel"]) for r in rows("ctl_ppl.csv")
       if r["bits"] == "6" and r["budget"] == "0.01" and float(r["sigma"]) == 0}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})

for i, v in enumerate(NAMES):
    u, p = ppl[v, "uniform"], ppl[v, "per_layer"]
    if math.isfinite(u):
        a.plot([p, u], [i, i], color=GRID, lw=2, zorder=1)
        a.scatter(u, i, s=34, color="#eb6834", edgecolor="white", lw=1, zorder=3, label="uniform" if i == 0 else None)
    else:
        f32 = next(float(r["rel"]) for r in csv.DictReader(open(os.path.join(R, "ablation.csv")))
                   if r["variant"] == v and r["dtype"] == "fp32" and r["config"] == "uniform1")
        a.scatter(f32, i, s=34, facecolor="white", edgecolor="#eb6834", lw=1.4, zorder=3)
        a.text(f32 * 1.12, i, "32-bit (16-bit gave NaN)", va="center", color=MUTED, fontsize=7)
    a.scatter(p, i, s=34, color="#2a78d6", marker="s", edgecolor="white", lw=1, zorder=3, label="per-layer" if i == 0 else None)
a.set_xscale("log")
a.set_xticks([1, 2, 4, 8, 16], ["1×", "2×", "4×", "8×", "16×"])
a.set_xlim(0.95, 24)
a.minorticks_off()
a.set_yticks(range(len(NAMES)), NAMES.values())
a.invert_yaxis()
a.set_xlabel("perplexity ÷ same model without converters")
a.set_title("(a) 6-bit, 1% of MACs digital", loc="left", fontsize=8.5)
a.grid(axis="x", color=GRID, lw=0.6)
a.legend(frameon=False, loc="lower right")

sens = [r for r in rows("ctl_sens.csv") if r["layer"] == "b6.o_proj"]
for v, label, color, marker in (("dense", "dense", "#2a78d6", "o"), ("dense_lora", "dense + LoRA", "#1baf7a", "s"),
                                ("p4096_nolora", "pruned, no LoRA", "#eda100", "^"), ("p4096_lora", "pruned + LoRA", "#4a3aa7", "D")):
    pts = sorted((100 * int(r["k"]) / int(r["n_in"]), float(r["kl"])) for r in sens if r["variant"] == v)
    x, y = zip(*pts)
    b.plot(x, y, color=color, lw=2, marker=marker, ms=4.5, label=label)
b.set_yscale("log")
b.set_xlabel("digital share of this layer's inputs (%)")
b.set_ylabel("KL from exact output, this layer alone analog")
b.set_title("(b) Granite, block 6 output projection", loc="left", fontsize=8.5)
b.grid(axis="y", color=GRID, lw=0.6)
b.tick_params(axis="y", colors=MUTED)
b.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.02, 0.53))
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = os.path.join(R, "controls.png")
fig.savefig(out, dpi=250)
print(out)
