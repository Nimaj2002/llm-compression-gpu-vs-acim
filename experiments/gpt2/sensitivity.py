"""Per-layer sensitivity: delta log-ppl of changing ONE analog layer's converters (ADC or DAC) or ONE block's FFN width.
Resumable CSV. usage: python sensitivity.py [--ckpt path] [--tag dense] [--windows 8] [--prune]"""
import argparse, csv, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, analog_sim as A

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt"); ap.add_argument("--tag", default="dense"); ap.add_argument("--windows", type=int, default=8)
ap.add_argument("--prune", action="store_true", help="also zero-shot per-block FFN pruning sensitivity (dense only)")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"sens_{a.tag}.csv"); os.makedirs(os.path.dirname(out), exist_ok=True)
m, L = A.load_model(dev, a.ckpt); d = A.Data(a.windows)
base = A.ppl(m, d, dev); print("ideal ppl", base, flush=True)
done = set()
if os.path.exists(out): done = {(r["layer"], r["kind"], r["bits"]) for r in csv.DictReader(open(out))}
f = open(out, "a", newline=""); w = csv.writer(f)
if not done: w.writerow(["layer", "kind", "bits", "ppl", "dlogppl", "base_ppl"]); f.flush()
def rec(layer, kind, bits, p):
    w.writerow([layer, kind, bits, round(p, 4), round(math.log(p / base), 5), round(base, 4)]); f.flush()
t0 = time.time()
for n in L:
    for kind in ("adc", "dac"):
        for bits in (6, 5, 4):
            if (n, kind, str(bits)) in done: continue
            A.configure(L, {n: (None, bits) if kind == "adc" else (bits, None)})
            rec(n, kind, bits, A.ppl(m, d, dev))
    print(n, f"{time.time() - t0:.0f}s", flush=True)
A.configure(L, {})
if a.prune:
    for b in range(12):
        mlp = m.transformer.h[b].mlp; w1, b1, w2 = mlp.c_fc.weight, mlp.c_fc.bias, mlp.c_proj.weight
        for k in (2304, 1536, 768):
            if (f"b{b}.ffn", "prune", str(k)) in done: continue
            A.prune_block_ffn(m, b, k); rec(f"b{b}.ffn", "prune", k, A.ppl(m, d, dev))
            mlp.c_fc.weight, mlp.c_fc.bias, mlp.c_proj.weight = w1, b1, w2        # restore
        print("prune block", b, flush=True)
print("done", flush=True)
