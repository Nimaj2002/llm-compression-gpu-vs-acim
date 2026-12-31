"""Where should the digital MACs go? Per-layer outlier-channel allocation for ACIM converters.

Uniform split sends the same fraction of every layer's input channels to digital. Here each layer gets its own
channel count, chosen to minimise the summed output damage for a given total number of digital MACs.
  1. sensitivity : one layer analog at a time (all others exact), KL(exact || perturbed) on TRAIN text, per level
  2. allocate    : greedy on each layer's lower convex hull (KL removed per extra digital MAC)
  3. evaluate    : perplexity with every layer analog, on held-out TEST windows, uniform vs per-layer at equal budget
The converter maths (512-row tiles, per-token DAC/ADC ranging, 0.99 lm_head clip when nothing is digital) is the same
as in 09_granite_converter_outliers_v3.ipynb.
"""
import csv, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F
import granite_common as G

TILE, HEAD_Q = 512, 0.99
LEVELS = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08)          # fraction of a layer's input channels sent digital


def qsym(x, bits, rng):
    lv = 2 ** (bits - 1) - 1
    st = rng / lv
    return torch.clamp(torch.round(x / st), -lv, lv) * st


def rng_of(a, q):
    if q >= 1.0:
        return a.amax(-1, keepdim=True).clamp_min(1e-6)
    k = max(1, int(round((1 - q) * a.shape[-1])))
    return a.topk(k, dim=-1).values[..., -1:].clamp_min(1e-6)


class AnalogLinear(nn.Module):
    def __init__(self, lin, name):
        super().__init__()
        self.weight, self.bias, self.name = lin.weight, lin.bias, name
        self.n_out, self.n_in = lin.weight.shape
        self.bits, self.k, self.calib, self.amax, self.order = None, 0, False, None, None

    @torch.no_grad()
    def forward(self, x):
        if self.calib:
            a = x.abs().amax(tuple(range(x.dim() - 1))).float()
            self.amax = a if self.amax is None else torch.maximum(self.amax, a)
            return F.linear(x, self.weight, self.bias)
        if self.bits is None:
            return F.linear(x, self.weight, self.bias)
        b, dt = self.bits, x.dtype
        xf, out, q = x.float(), 0, (HEAD_Q if self.name == "lm_head" else 1.0)
        if self.k > 0:
            idx = self.order[:self.k]
            out = xf[..., idx] @ self.weight[:, idx].float().t()          # digital, full precision
            xf = xf.clone()
            xf[..., idx] = 0
            q = 1.0
        xq = qsym(xf, b, rng_of(xf.abs(), q))
        for s in range(0, self.n_in, TILE):
            y = xq[..., s:s + TILE] @ self.weight[:, s:s + TILE].float().t()
            out = out + qsym(y, b, rng_of(y.abs(), 1.0))
        if self.bias is not None:
            out = out + self.bias.float()
        return out.clamp(-65000, 65000).to(dt)


def make_analog(model):
    layers = []
    for i, blk in enumerate(model.model.layers):
        for parent, names in ((blk.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")), (blk.mlp, ("gate_proj", "up_proj", "down_proj"))):
            for n in names:
                a = AnalogLinear(getattr(parent, n), n)
                a.key = f"b{i}.{n}"
                setattr(parent, n, a)
                layers.append(a)
    h = AnalogLinear(model.lm_head, "lm_head")
    h.key = "lm_head"
    model.lm_head = h
    layers.append(h)
    return layers


@torch.no_grad()
def calibrate(model, L, ids, n=4, ctx=1024):
    """Rank each layer's input channels by their largest |x| on training text."""
    dev = next(model.parameters()).device
    for l in L:
        l.calib, l.amax = True, None
    for i in range(n):
        model(ids[i * ctx:(i + 1) * ctx][None].to(dev))
    for l in L:
        l.calib = False
        l.order = l.amax.argsort(descending=True)


def n_digital(layer, frac):
    return 0 if frac == 0 else max(1, int(round(frac * layer.n_in)))


def mac_fraction(L, ks):
    return sum(ks[l.key] * l.n_out for l in L) / sum(l.n_in * l.n_out for l in L)


def read_rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


@torch.no_grad()
def sensitivity(model, L, ids, bits, path, variant, windows=2, ctx=512, start=8 * 1024):
    """One layer analog at a time. Resumable: finished (variant, bits, layer, k) rows are skipped."""
    dev = next(model.parameters()).device
    xs = [ids[start + i * ctx:start + (i + 1) * ctx][None].to(dev) for i in range(windows)]
    for l in L:
        l.bits, l.k = None, 0
    ref = [F.log_softmax(model(x).logits.float(), -1).cpu() for x in xs]
    have = {(r["layer"], int(r["k"])) for r in read_rows(path) if r["variant"] == variant and int(r["bits"]) == bits}
    t0 = time.time()
    for n, l in enumerate(L):
        for k in sorted({n_digital(l, f) for f in LEVELS}):
            if (l.key, k) in have:
                continue
            l.bits, l.k = bits, k
            kl = 0.0
            for x, r in zip(xs, ref):
                lp = F.log_softmax(model(x).logits.float(), -1)[0]
                for s in range(0, ctx, 64):                              # chunked: keeps GPU memory flat
                    rr = r[0, s:s + 64].to(lp.device)
                    kl += (rr.exp() * (rr - lp[s:s + 64])).sum().item()
            kl /= windows * ctx
            G.log_row(path, dict(variant=variant, bits=bits, layer=l.key, k=k, n_in=l.n_in, n_out=l.n_out, kl=kl))
        l.bits, l.k = None, 0
        if (n + 1) % 20 == 0:
            print(f"  sensitivity {variant} {bits}-bit: {n + 1}/{len(L)} layers, {time.time() - t0:.0f}s", flush=True)


def _hull(points):
    """Lower convex hull of (cost, damage) points, sorted by cost, keeping only points that reduce damage."""
    h = []
    for p in sorted(points):
        if h and p[1] >= h[-1][1]:
            continue
        while len(h) > 1 and (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) >= (p[1] - h[-2][1]) * (h[-1][0] - h[-2][0]):
            h.pop()
        h.append(p)
    return h


def allocate(L, rows, budget):
    """rows: sensitivity rows for one (variant, bits). budget: digital MACs as a fraction of all MACs. -> {layer: k}."""
    total = sum(l.n_in * l.n_out for l in L)
    table = {}
    for r in rows:
        kl = float(r["kl"])
        table.setdefault(r["layer"], {})[int(r["k"])] = kl if math.isfinite(kl) else 1e6
    ks, steps = {}, []
    for l in L:
        h = _hull([(k * l.n_out, kl, k) for k, kl in table[l.key].items()])
        ks[l.key] = h[0][2]
        for a, b in zip(h, h[1:]):
            steps.append(((a[1] - b[1]) / (b[0] - a[0]), l.key, b[0] - a[0], b[2]))
    spent = sum(ks[l.key] * l.n_out for l in L)
    closed = set()
    for _, key, cost, k in sorted(steps, key=lambda s: -s[0]):
        if key in closed:
            continue
        if spent + cost > budget * total:
            closed.add(key)                       # later steps of this layer build on this one
            continue
        ks[key] = k
        spent += cost
    return ks


@torch.no_grad()
def evaluate(model, L, test_ids, ks, bits, windows=16):
    for l in L:
        l.bits, l.k = bits, ks[l.key]
    p = G.perplexity(model, test_ids, n_windows=windows, bs=1)
    for l in L:
        l.bits, l.k = None, 0
    return p


def run(model, L, train_ids, test_ids, variant, plan, outdir="results", windows=16):
    """plan: {bits: (budgets,)}. Writes alloc_sens.csv, alloc_ppl.csv and alloc_ks.json into outdir."""
    sens, res, ksf = (os.path.join(outdir, f) for f in ("alloc_sens.csv", "alloc_ppl.csv", "alloc_ks.json"))
    os.makedirs(outdir, exist_ok=True)
    calibrate(model, L, train_ids)
    saved = json.load(open(ksf)) if os.path.exists(ksf) else {}
    print(variant, "ideal ppl", round(G.perplexity(model, test_ids, n_windows=windows, bs=1), 3), flush=True)
    for bits, budgets in plan.items():
        sensitivity(model, L, train_ids, bits, sens, variant)
        rows = [r for r in read_rows(sens) if r["variant"] == variant and int(r["bits"]) == bits]
        for budget in budgets:
            for method in ("uniform", "per_layer"):
                key = f"{variant}|{bits}|{budget}|{method}"
                if any(r["key"] == key for r in read_rows(res)):
                    continue
                ks = {l.key: n_digital(l, budget) for l in L} if method == "uniform" else allocate(L, rows, budget)
                saved[key] = ks
                json.dump(saved, open(ksf, "w"))
                t = time.time()
                p = evaluate(model, L, test_ids, ks, bits, windows)
                row = dict(key=key, variant=variant, bits=bits, method=method, budget=budget, mac_frac=round(mac_fraction(L, ks), 6),
                           ppl=round(p, 3), windows=windows, secs=round(time.time() - t))
                G.log_row(res, row)
                print(row, flush=True)
                G.free()
