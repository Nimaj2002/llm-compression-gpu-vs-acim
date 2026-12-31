"""Controls for "does structured FFN pruning change what analog converters tolerate?"
Same converter maths and allocation as granite_outlier_alloc.py, plus: optional analog weight noise, outlier statistics
(the "why"), 40 test windows with a bootstrap interval, and a LoRA seed so pruning and fine-tuning can be separated.
"""
import json, math, os, random, time
import torch, torch.nn.functional as F
import granite_common as G
import granite_outlier_alloc as A

BUDGETS = {6: (0.005, 0.01, 0.02), 8: (0.0025, 0.005, 0.01)}
SENS_BITS = 6                      # per-layer allocation is run at this precision only (8-bit is uniform only)
NOISE = (0.002, 0.005)             # weight noise std, as a fraction of the tile's largest |weight|
WINDOWS = 40


class NoisyLinear(A.AnalogLinear):
    sigma = 0.0

    @torch.no_grad()
    def forward(self, x):
        if self.calib or self.bits is None or self.sigma == 0:
            return super().forward(x)
        # fixed noise per layer (same seed every call) on the analog weights; digital columns are exact
        clean = self.weight
        g = torch.Generator(clean.device).manual_seed(self.seed)
        noisy = clean.float()
        parts = []
        for s in range(0, self.n_in, A.TILE):
            w = noisy[:, s:s + A.TILE]
            parts.append(w + self.sigma * w.abs().amax() * torch.randn(w.shape, generator=g, device=w.device))
        wn = torch.cat(parts, 1)
        b, dt = self.bits, x.dtype
        xf, out, q = x.float(), 0, (A.HEAD_Q if self.name == "lm_head" else 1.0)
        if self.k > 0:
            idx = self.order[:self.k]
            out = xf[..., idx] @ clean[:, idx].float().t()
            xf = xf.clone()
            xf[..., idx] = 0
            q = 1.0
        xq = A.qsym(xf, b, A.rng_of(xf.abs(), q))
        for s in range(0, self.n_in, A.TILE):
            y = xq[..., s:s + A.TILE] @ wn[:, s:s + A.TILE].t()
            out = out + A.qsym(y, b, A.rng_of(y.abs(), 1.0))
        if self.bias is not None:
            out = out + self.bias.float()
        return out.clamp(-65000, 65000).to(dt)


def make_analog(model):
    A.AnalogLinear, base = NoisyLinear, A.AnalogLinear
    try:
        L = A.make_analog(model)
    finally:
        A.AnalogLinear = base
    for i, l in enumerate(L):
        l.seed = 1000 + i
    return L


@torch.no_grad()
def window_nll(model, ids, n=WINDOWS, ctx=1024):
    dev = next(model.parameters()).device
    out = []
    for i in range(min(n, len(ids) // ctx)):
        x = ids[i * ctx:(i + 1) * ctx][None].to(dev)
        lg = model(x).logits[0, :-1].float()
        out.append(F.cross_entropy(lg, x[0, 1:]).item())
    return out


def summary(nll, boot=2000):
    """perplexity, 95% bootstrap interval over windows, perplexity of the first 16 windows (comparable with earlier runs)."""
    ex = lambda v: math.exp(min(sum(v) / len(v), 50))
    if not all(math.isfinite(v) for v in nll):
        return float("nan"), float("nan"), float("nan"), float("nan")
    rnd = random.Random(0)
    bs = sorted(ex(rnd.choices(nll, k=len(nll))) for _ in range(boot))
    return ex(nll), bs[int(0.025 * boot)], bs[int(0.975 * boot)], ex(nll[:16])


@torch.no_grad()
def layer_stats(model, L, ids, path, variant, windows=2, ctx=512, start=8 * 1024):
    """Per layer, on training text: how outlier-heavy the DAC inputs and ADC outputs are, and the layer's own 6-bit error."""
    dev = next(model.parameters()).device
    acc = {}

    def hook(l, args):
        x = args[0].float().reshape(-1, l.n_in)
        x = x[x.abs().sum(-1) > 0]
        top = l.order[:A.n_digital(l, 0.01)]
        rms = x.pow(2).mean(-1).sqrt().clamp_min(1e-9)
        rest = x.clone()
        rest[:, top] = 0
        rms2 = rest.pow(2).mean(-1).sqrt().clamp_min(1e-9)
        W = l.weight.float()
        y = x @ W.t()
        ratio = []
        for s in range(0, l.n_in, A.TILE):
            t = rest[:, s:s + A.TILE] @ W[:, s:s + A.TILE].t()
            ratio.append((t.abs().amax(-1) / t.pow(2).mean(-1).sqrt().clamp_min(1e-9)).mean())
        row = dict(in_ratio=(x.abs().amax(-1) / rms).mean().item(),
                   in_ratio_wo1=(rest.abs().amax(-1) / rms2).mean().item(),
                   top1_share=torch.isin(x.abs().argmax(-1), top).float().mean().item(),
                   out_ratio=torch.stack(ratio).mean().item())
        keep = (l.bits, l.k)
        for tag, k in (("err0", 0), ("err1", A.n_digital(l, 0.01))):
            l.bits, l.k = 6, k
            ya = type(l).forward(l, x[None].to(args[0].dtype))[0].float()
            yb = y + (l.bias.float() if l.bias is not None else 0)
            row[tag] = ((ya - yb).norm() / yb.norm().clamp_min(1e-9)).item()
        l.bits, l.k = keep
        acc.setdefault(l.key, []).append(row)

    hs = [l.register_forward_pre_hook(hook) for l in L]
    for i in range(windows):
        model(ids[start + i * ctx:start + (i + 1) * ctx][None].to(dev))
    for h in hs:
        h.remove()
    for l in L:
        rows = acc[l.key]
        G.log_row(path, dict(variant=variant, layer=l.key, kind=l.name,
                             **{k: round(sum(r[k] for r in rows) / len(rows), 5) for k in rows[0]}))


def evaluate(model, L, test_ids, ks, bits, sigma=0.0):
    for l in L:
        l.bits, l.k, l.sigma = bits, ks[l.key], sigma
    nll = window_nll(model, test_ids)
    for l in L:
        l.bits, l.k, l.sigma = None, 0, 0.0
    return nll


def run(model, L, train_ids, test_ids, variant, outdir="results"):
    os.makedirs(outdir, exist_ok=True)
    p = lambda f: os.path.join(outdir, f)
    A.calibrate(model, L, train_ids)
    ideal = None

    def record(bits, method, budget, sigma, ks, nll):
        ppl, lo, hi, ppl16 = summary(nll)
        row = dict(variant=variant, bits=bits, method=method, budget=budget, sigma=sigma,
                   mac_frac=round(A.mac_fraction(L, ks), 6) if ks else 0, ppl=round(ppl, 3), lo=round(lo, 3),
                   hi=round(hi, 3), ppl16=round(ppl16, 3), rel=round(ppl / ideal, 4) if ideal else 1.0)
        G.log_row(p("ctl_ppl.csv"), row)
        G.log_row(p("ctl_nll.csv"), dict(variant=variant, bits=bits, method=method, budget=budget, sigma=sigma,
                                          nll=" ".join(f"{v:.5f}" for v in nll)))
        print("RESULT," + ",".join(str(v) for v in row.values()), flush=True)
        return ppl

    ideal = record(0, "ideal", 0, 0, None, window_nll(model, test_ids))
    layer_stats(model, L, train_ids, p("ctl_stats.csv"), variant)
    sens = p("ctl_sens.csv")
    A.sensitivity(model, L, train_ids, SENS_BITS, sens, variant)
    rows = [r for r in A.read_rows(sens) if r["variant"] == variant]
    saved = {}
    for bits, budgets in BUDGETS.items():
        for budget in budgets:
            for method in (("uniform", "per_layer") if bits == SENS_BITS else ("uniform",)):
                ks = {l.key: A.n_digital(l, budget) for l in L} if method == "uniform" else A.allocate(L, rows, budget)
                saved[f"{bits}|{budget}|{method}"] = ks
                record(bits, method, budget, 0, ks, evaluate(model, L, test_ids, ks, bits))
    json.dump(saved, open(p(f"ctl_ks_{variant}.json"), "w"))
    for sigma in NOISE:                                             # does the ranking survive weight noise?
        for method in ("uniform", "per_layer"):
            ks = saved[f"6|0.01|{method}"]
            record(6, method, 0.01, sigma, ks, evaluate(model, L, test_ids, ks, 6, sigma))
    report(L, variant, rows, saved, outdir)
    G.free()


def report(L, variant, rows, saved, outdir):
    """Compact 'why' lines for the log."""
    kinds = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head")
    kl = {(r["layer"], int(r["k"])): float(r["kl"]) for r in rows}
    st = [r for r in A.read_rows(os.path.join(outdir, "ctl_stats.csv")) if r["variant"] == variant]
    med = lambda v: sorted(v)[len(v) // 2]
    for kind in kinds:
        ls = [l for l in L if l.name == kind]
        s = [r for r in st if r["kind"] == kind]
        vals = [med([float(r[c]) for r in s]) for c in ("in_ratio", "in_ratio_wo1", "top1_share", "out_ratio", "err0", "err1")]
        k1 = [kl[(l.key, A.n_digital(l, 0.01))] for l in ls]
        k1 = [v if math.isfinite(v) else 1e6 for v in k1]
        alloc = sum(saved["6|0.01|per_layer"][l.key] / l.n_in for l in ls) / len(ls)
        print(f"WHY,{variant},{kind}," + ",".join(f"{v:.3f}" for v in vals) + f",{sum(k1):.4g},{max(k1):.4g},{alloc:.4f}", flush=True)
    worst = sorted(((kl[(l.key, A.n_digital(l, 0.01))], l.key) for l in L), key=lambda t: -t[0] if math.isfinite(t[0]) else -1e9)[:5]
    print(f"WORST,{variant}," + ",".join(f"{k}:{v:.4g}" for v, k in worst), flush=True)
