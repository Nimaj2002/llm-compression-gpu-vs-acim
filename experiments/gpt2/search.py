"""Per-layer converter search: minimise analog energy subject to a perplexity-increase budget.

Model:  d log-ppl(config) ~= sum_layers [ s_adc(l, a_l) + s_dac(l, d_l) ]      (one-at-a-time sensitivities, additive)
        energy(config)    =  cost_model.analog_energy (per layer, HARP-calibrated)
Exact multiple-choice-knapsack DP over discretised d log-ppl; every chosen config is then RE-MEASURED with the real
simulator on HELD-OUT text, so the additivity assumption is checked, not trusted.
usage: python search.py --tag dense [--ffn 3072] [--ckpt path] [--no-validate]
"""
import argparse, csv, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cost_model as cmod

HERE = os.path.dirname(os.path.abspath(__file__))
BITS = (8, 6, 5, 4)
Q = 0.0005                      # d log-ppl resolution of the DP (0.05 % perplexity); costs are rounded UP so 'free' options cannot accumulate
NMAX = 1600


def load_sens(tag):
    s = {}
    for r in csv.DictReader(open(os.path.join(HERE, "results", f"sens_{tag}.csv"))):
        if r["kind"] in ("adc", "dac"): s[(r["layer"], r["kind"], int(r["bits"]))] = max(0.0, float(r["dlogppl"]))
    return s


def dp_search(ffn, sens):
    L = cmod.layers(ffn); names = [n for n in L if (n, "adc", 6) in sens]
    opts = []                    # per layer: list of (energy_mJ, dq, (a, d))
    for n in names:
        o = []
        for a in BITS:
            for d in BITS:
                dl = (0 if a == 8 else sens[(n, "adc", a)]) + (0 if d == 8 else sens[(n, "dac", d)])
                o.append((cmod.C * L[n]["e8"] * cmod.scale(a, d), int(math.ceil(dl / Q - 1e-9)), (a, d)))
        opts.append(o)
    INF = 1e18; dp = np.full(NMAX + 1, INF); dp[0] = 0.0; choice = []
    for o in opts:
        new = np.full(NMAX + 1, INF); ch = np.full(NMAX + 1, -1, dtype=np.int16)
        for k, (e, dq, _) in enumerate(o):
            if dq > NMAX: continue
            cand = np.full(NMAX + 1, INF); cand[dq:] = dp[: NMAX + 1 - dq] + e
            better = cand < new; new[better] = cand[better]; ch[better] = k
        dp = new; choice.append(ch)
    fixed = cmod.analog_energy_mJ(ffn, {}) - sum(cmod.C * L[n]["e8"] for n in L)     # residual PPU layers (constant) + layers w/o sensitivity data
    for n in L:
        if n not in names: fixed += cmod.C * L[n]["e8"]
    return names, opts, dp, choice, fixed


def backtrack(names, opts, choice, j):
    cfg = {}
    for i in range(len(names) - 1, -1, -1):
        k = choice[i][j]; e, dq, ad = opts[i][k]; cfg[names[i]] = ad; j -= dq
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="dense"); ap.add_argument("--ffn", type=int, default=3072); ap.add_argument("--ckpt")
    ap.add_argument("--val-windows", type=int, default=16); ap.add_argument("--val-start", type=int, default=8, help="first held-out window; must be >= the number of windows used by sensitivity.py"); ap.add_argument("--no-validate", action="store_true")
    a = ap.parse_args()
    ffn = [a.ffn] * 12; sens = load_sens(a.tag)
    names, opts, dp, choice, fixed = dp_search(ffn, sens)
    E8 = cmod.analog_energy_mJ(ffn, {})
    budgets = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7]
    plan = []                                           # (label, cfg, predicted dlog)
    for b in budgets:
        j = int(round(b / Q)); j = min(range(j + 1), key=lambda x: dp[x])          # best state within budget
        plan.append((f"mix@{b}", backtrack(names, opts, choice, j), j * Q))
    for u in (8, 6, 5, 4):
        plan.append((f"uniform{u}", {n: (u, u) for n in names}, sum((0 if u == 8 else sens[(n, "adc", u)] + sens[(n, "dac", u)]) for n in names)))
    rows = []
    sim = None
    if not a.no_validate:
        import torch, analog_sim as A
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m, L = A.load_model(dev, a.ckpt); val = A.Data(a.val_windows, start=a.val_start); base = A.ppl(m, val, dev)
        sim = (A, m, L, val, dev, base); print("held-out ideal ppl", round(base, 3), flush=True)
    for label, cfg, pred in plan:
        r = dict(label=label, pred_dlog=round(pred, 4), ffn=a.ffn,
                 energy_mJ=cmod.analog_energy_mJ(ffn, cfg), area_mm2=cmod.analog_area_mm2(ffn, cfg),
                 energy_ratio=cmod.analog_energy_mJ(ffn, cfg) / E8, n_layers_below_8b=sum(1 for v in cfg.values() if v != (8, 8)),
                 cfg=json.dumps({k: list(v) for k, v in cfg.items()}))
        if sim:
            A, m, L, val, dev, base = sim
            # cfg is (adc, dac); configure() wants (dac, adc)
            A.configure(L, {n: (dd, aa) for n, (aa, dd) in cfg.items()}); p = A.ppl(m, val, dev)
            r.update(ppl=round(p, 3), actual_dlog=round(math.log(p / base), 4))
        rows.append(r); print({k: r[k] for k in r if k != "cfg"}, flush=True)
    out = os.path.join(HERE, "results", f"search_{a.tag}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
