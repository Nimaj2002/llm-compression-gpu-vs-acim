"""Unstructured (Wanda) pruning of Granite's FFN, the kind of sparsity InferFast (ICS'26) accelerates on Ampere/Hopper.
InferFast needs sm_80+, so it cannot run on a T4; here we measure what the same zeros do on our two platforms:
  analog : do scattered zeros free any columns or 512x512 tiles, and do they change converter tolerance?
  T4     : does an off-the-shelf sparse (CSR) kernel gain anything over dense GEMM?
"""
import math, random, statistics, time
import torch, torch.nn as nn, torch.nn.functional as F
import granite_common as G

FFN = ("gate_proj", "up_proj", "down_proj")


def wanda_mask(W, col_norm, sparsity):
    """Wanda: score |W_ij| * ||x_j||, drop the lowest `sparsity` share inside every output row. -> bool mask (kept)."""
    k = int(round(sparsity * W.shape[1]))
    mask = torch.ones(W.shape, dtype=torch.bool, device=W.device)
    for s in range(0, W.shape[0], 1024):
        score = W[s:s + 1024].float().abs() * col_norm
        drop = score.topk(k, dim=1, largest=False).indices
        mask[s:s + 1024].scatter_(1, drop, False)
    return mask


@torch.no_grad()
def column_norms(model, calib, chunks=8, ctx=512):
    """L2 norm of every FFN layer's input channels on training text."""
    dev = next(model.parameters()).device
    acc, hs = {}, []
    for i, blk in enumerate(model.model.layers):
        for n in FFN:
            def hook(m, a, key=(i, n)):
                v = a[0].detach().float().pow(2).sum((0, 1))
                acc[key] = acc.get(key, 0) + v
            hs.append(getattr(blk.mlp, n).register_forward_pre_hook(hook))
    for c in range(min(chunks, len(calib) // ctx)):
        model(calib[c * ctx:(c + 1) * ctx][None].to(dev))
    for h in hs:
        h.remove()
    return {k: v.sqrt() for k, v in acc.items()}


@torch.no_grad()
def prune_unstructured(model, sparsity, calib):
    """Zero the FFN weights in place. -> {(block, name): mask}."""
    norms = column_norms(model, calib)
    masks = {}
    for (i, n), v in norms.items():
        lin = getattr(model.model.layers[i].mlp, n)
        masks[(i, n)] = wanda_mask(lin.weight.data, v, sparsity)
        lin.weight.data.mul_(masks[(i, n)])
    return masks


class LoRALin(nn.Module):
    """LoRA on a frozen linear layer; with a mask, pruned weights stay exactly zero during and after training."""

    def __init__(self, lin, mask, r, alpha):
        super().__init__()
        self.lin, self.mask, self.scale = lin, mask, alpha / r
        lin.weight.requires_grad_(False)
        dev = lin.weight.device
        self.A = nn.Parameter(torch.empty(r, lin.weight.shape[1], device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(lin.weight.shape[0], r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        W = self.lin.weight
        if self.mask is None:
            d = F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
            return F.linear(x, W, self.lin.bias) + self.scale * d
        Wm = (W.float() + self.scale * (self.B @ self.A).float()) * self.mask
        return F.linear(x, Wm.to(x.dtype), self.lin.bias)

    @torch.no_grad()
    def merged(self):
        W = self.lin.weight.data
        new = W.float() + self.scale * (self.B.float() @ self.A.float())
        if self.mask is not None:
            new *= self.mask
        W.copy_(new)
        return self.lin


def lora_recover(model, train_ids, masks, steps=None, log=50):
    """Same recipe as G.lora_recover (rank, data, schedule, seed), but mask-aware and without peft."""
    c = dict(G.LORA)
    steps = steps or c["steps"]
    dev = next(model.parameters()).device
    torch.manual_seed(c["seed"])
    wraps = []
    for i, blk in enumerate(model.model.layers):
        for parent, names in ((blk.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")), (blk.mlp, FFN)):
            for n in names:
                w = LoRALin(getattr(parent, n), masks.get((i, n)), c["r"], c["alpha"])
                setattr(parent, n, w)
                wraps.append((parent, n, w))
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for _, _, w in wraps:
        w.A.requires_grad_(True)
        w.B.requires_grad_(True)
        params += [w.A, w.B]
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    opt = torch.optim.AdamW(params, lr=c["lr"], weight_decay=0.0)
    warm = 20
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=G.CUDA)
    g = torch.Generator().manual_seed(c["seed"])
    N = len(train_ids) - c["seq"] - 1
    model.train()
    t0, run, bad = time.time(), [], 0
    for step in range(steps):
        i = torch.randint(0, N, (c["bs"],), generator=g)
        x = torch.stack([train_ids[j:j + c["seq"]] for j in i]).to(dev)
        with torch.autocast("cuda" if G.CUDA else "cpu", dtype=torch.float16 if G.CUDA else torch.bfloat16, enabled=G.CUDA):
            loss = model(input_ids=x, labels=x).loss
        if not torch.isfinite(loss):
            bad += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        run.append(loss.item())
        if (step + 1) % log == 0:
            print(f"  step {step + 1}/{steps} loss {sum(run[-log:]) / len(run[-log:]):.3f}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"  skipped (non-finite) batches: {bad}/{steps}", flush=True)
    for parent, n, w in wraps:
        setattr(parent, n, w.merged())
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    return model.eval()


def zero_structure(model, masks, tile=512):
    """What an analog crossbar could skip: whole zero input columns, whole zero tiles. Also the achieved sparsity."""
    zw = tw = zc = tc = zt = tt = 0
    for (i, n), m in masks.items():
        W = getattr(model.model.layers[i].mlp, n).weight
        nz = W != 0
        zw += (~nz).sum().item()
        tw += W.numel()
        zc += (~nz.any(0)).sum().item()
        tc += W.shape[1]
        for r in range(0, W.shape[0], tile):
            for c in range(0, W.shape[1], tile):
                zt += int(not nz[r:r + tile, c:c + tile].any())
                tt += 1
    return dict(sparsity=round(zw / tw, 4), zero_columns=zc, columns=tc, zero_tiles=zt, tiles=tt)


def _median_ms(fn, reps):
    for _ in range(5):
        fn()
    out = []
    for _ in range(reps):
        G.sync()
        t = time.perf_counter()
        fn()
        G.sync()
        out.append(time.perf_counter() - t)
    return 1e3 * statistics.median(out)


@torch.no_grad()
def spmm_bench(W, col_norm, sparsities=(0.0, 0.5, 0.7, 0.9, 0.99), tokens=(1, 128), reps=100):
    """One real FFN matrix on the GPU: dense GEMM against torch CSR, decode (1 token) and prefill (128)."""
    rows = []
    for s in sparsities:
        Ws = W.float() * (wanda_mask(W, col_norm, s) if s else 1)
        csr = Ws.to_sparse_csr()
        nnz, n_out, n_in = csr.values().numel(), *Ws.shape
        mb = dict(dense16_MB=2 * n_out * n_in / 1e6,
                  csr16_MB=(nnz * (2 + 4) + 4 * (n_out + 1)) / 1e6,           # fp16 values, int32 columns
                  bitmap16_MB=(nnz * 2 + n_out * n_in / 8) / 1e6)             # fp16 values + 1 bit per weight
        W16 = Ws.half()
        try:
            csr16 = csr.to(torch.float16)
            torch.sparse.mm(csr16, torch.zeros(n_in, 2, dtype=torch.float16, device=W.device))
        except Exception:
            csr16 = None
        for n in tokens:
            x = torch.randn(n, n_in, device=W.device)
            x16, xt = x.half(), x.t().contiguous()
            row = dict(sparsity=s, tokens=n, nnz=nnz,
                       dense_fp16_ms=_median_ms(lambda: F.linear(x16, W16), reps),
                       dense_fp32_ms=_median_ms(lambda: F.linear(x, Ws), reps),
                       csr_fp32_ms=_median_ms(lambda: torch.sparse.mm(csr, xt), reps),
                       csr_fp16_ms=_median_ms(lambda: torch.sparse.mm(csr16, x16.t().contiguous()), reps) if csr16 is not None else float("nan"),
                       **mb)
            rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return rows
