"""Converter-aware accuracy simulator for GPT-2 small on an ACIM accelerator (pure PyTorch, CPU or GPU).

What is modelled (per analog layer = every block FC layer + lm_head, i.e. exactly what HARP maps to ACIM):
  * DAC : input x quantised to `dac` bits, symmetric, per-token range = DAC_Q quantile of |x| (outlier clipping)
  * tiling: the input dimension is split in 512-row tiles (HARP tile_rows); every tile produces a partial sum
  * ADC : each tile's partial sum is clipped to a STATIC per-tile range (calibrated once on ideal activations,
          `CLIP_Q` quantile of |y|) and quantised to `adc` bits; the digital side adds the tile outputs.
Not modelled: weight programming noise / drift / IR drop, bit-sliced weights. (AIHWKit models these; here only
the converter effect is isolated, which is the question.) Weights stay FP32 (analog conductances are not 'quantised').
"""
import math, torch, torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

TILE = 512
# Range policies (design choices of the converter, not of the model):
DAC_Q = {"lm_head": 0.99, "default": 1.0}   # per-token DAC range = this quantile of |x|. lm_head input (ln_f output) has outlier channels ~600x the median: abs-max ranging gives ppl 124 at 8 bit, 0.99-clip gives ideal ppl. Block layers need the full range (clipping them breaks the model).
ADC_MODE = "dyn"    # "dyn": per-token, per-tile range = ADC_Q quantile of |partial sum| ; "static": calibrated max per tile (cheaper hardware)
ADC_Q = 1.0         # per-token abs-max ADC range (0.999 / 0.99 clip measurably worse on GPT-2 blocks)


def clip_range(a, q):
    """per-row quantile of |a| over the last dim via top-k (cheap, works for 50k-wide lm_head)."""
    if q >= 1.0: return a.amax(-1, keepdim=True).clamp_min(1e-8)
    k = max(1, int(round((1 - q) * a.shape[-1])))
    return a.topk(k, dim=-1).values[..., -1:].clamp_min(1e-8)


def qsym(x, bits, rng):
    """symmetric uniform quantiser to `bits` over [-rng, rng] (rng broadcastable)."""
    levels = 2 ** (bits - 1) - 1
    step = rng / levels
    return torch.clamp(torch.round(x / step), -levels, levels) * step


class AnalogLinear(nn.Module):
    def __init__(self, weight, bias=None):
        super().__init__()
        self.weight, self.bias = weight, bias          # weight: (out, in); shared, not copied
        self.dac = self.adc = None                     # None = ideal (digital) layer
        self.rng = None                                # per-tile ADC range, set by calibrate()
        self.calibrating = False
        self.stats = []
        self.name = "default"

    def forward(self, x):
        if self.calibrating:                           # ideal compute, record per-tile |partial sum| quantile
            qs = []
            for k in range(0, self.weight.shape[1], TILE):
                y = x[..., k:k + TILE] @ self.weight[:, k:k + TILE].t()
                a = y.abs().flatten()
                if a.numel() > 2_000_000: a = a[torch.randint(0, a.numel(), (2_000_000,), device=a.device)]
                qs.append(a.max().item())
            self.stats.append(qs)
            return nn.functional.linear(x, self.weight, self.bias)
        if self.dac is None and self.adc is None:
            return nn.functional.linear(x, self.weight, self.bias)
        if self.dac is not None:
            x = qsym(x, self.dac, clip_range(x.abs(), DAC_Q.get(self.name, DAC_Q["default"])))
        out = 0
        for t, k in enumerate(range(0, self.weight.shape[1], TILE)):
            y = x[..., k:k + TILE] @ self.weight[:, k:k + TILE].t()
            if self.adc is not None:
                y = qsym(y, self.adc, clip_range(y.abs(), ADC_Q) if ADC_MODE == "dyn" else self.rng[t])
            out = out + y
        return out if self.bias is None else out + self.bias


def _lin(c):                                           # HF Conv1D (in,out) -> weight (out,in)
    return c.weight.data.t().contiguous(), c.bias.data


def load_model(device="cpu", ckpt=None):
    """GPT-2 small, fp32; block layers + tied lm_head replaced by AnalogLinear (ideal until configured).
    ckpt: path to a pickled (pruned/fine-tuned) GPT-2 whose block layers are nn.Linear (Kaggle notebook `ckpt/*.pt`);
    its weights replace the pretrained ones (any FFN width)."""
    m = GPT2LMHeadModel.from_pretrained("gpt2", torch_dtype=torch.float32).eval()
    src = None
    if ckpt:                                           # a pickled nn.Module (Kaggle notebook) or a state_dict (finetune_cpu.py)
        o = torch.load(ckpt, weights_only=False, map_location="cpu")
        src = {k: v.float() for k, v in (o.state_dict() if hasattr(o, "state_dict") else o).items()}
        m.load_state_dict({k: v for k, v in src.items() if k in ("transformer.wte.weight", "transformer.wpe.weight") or ".ln_" in k or k.startswith("transformer.ln_f")}, strict=False)
    layers = {}
    for b, blk in enumerate(m.transformer.h):
        for parent, name, tag in ((blk.attn, "c_attn", "qkv"), (blk.attn, "c_proj", "proj"), (blk.mlp, "c_fc", "fc1"), (blk.mlp, "c_proj", "fc2")):
            if src is not None:
                key = f"transformer.h.{b}.{'attn' if parent is blk.attn else 'mlp'}.{name}"
                w, bias = src[key + ".weight"].clone(), src[key + ".bias"].clone()
            else:
                w, bias = _lin(getattr(parent, name))
            al = AnalogLinear(nn.Parameter(w, requires_grad=False), nn.Parameter(bias, requires_grad=False))
            setattr(parent, name, al); layers[f"b{b}.{tag}"] = al; al.name = tag
    head = AnalogLinear(m.transformer.wte.weight, None)   # tied: shares the embedding matrix
    m.lm_head = head; layers["lm_head"] = head; head.name = "lm_head"
    return m.to(device), layers


def prune_block_ffn(m, b, k):
    """Physically shrink block b's FFN to its top-k units (L1 importance); returns nothing, edits m."""
    mlp = m.transformer.h[b].mlp
    fc1, fc2 = mlp.c_fc, mlp.c_proj                    # fc1.weight: (F, 768) ; fc2.weight: (768, F)
    score = fc1.weight.abs().sum(1) + fc2.weight.abs().sum(0)
    idx = score.topk(k).indices.sort().values
    fc1.weight = nn.Parameter(fc1.weight.data[idx].clone(), requires_grad=False); fc1.bias = nn.Parameter(fc1.bias.data[idx].clone(), requires_grad=False)
    fc2.weight = nn.Parameter(fc2.weight.data[:, idx].clone(), requires_grad=False)


class Data:
    def __init__(self, n_windows=8, ctx=1024, split="test", start=0):
        from datasets import load_dataset
        tok = GPT2TokenizerFast.from_pretrained("gpt2")
        ids = tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")[split]["text"]), return_tensors="pt").input_ids[0]
        n = min(n_windows, len(ids) // ctx - start)
        self.w = ids[start * ctx:(start + n) * ctx].view(n, ctx)


@torch.no_grad()
def ppl(m, data, device="cpu", bs=4):
    nll = n = 0
    for i in range(0, len(data.w), bs):
        x = data.w[i:i + bs].to(device)
        logits = m(x).logits[:, :-1].float()
        nll += nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item()
        n += x[:, 1:].numel()
    return math.exp(nll / n)


@torch.no_grad()
def calibrate(m, layers, calib, device="cpu"):
    """Per-tile ADC ranges from ideal activations (run once, with all converters off)."""
    for l in layers.values(): l.calibrating = True; l.stats = []
    for i in range(len(calib.w)): m(calib.w[i:i + 1].to(device))
    for l in layers.values():
        l.calibrating = False
        l.rng = torch.tensor([max(s[t] for s in l.stats) for t in range(len(l.stats[0]))], device=device)
        l.stats = []


def configure(layers, cfg):
    """cfg: {layer_name: (dac_bits|None, adc_bits|None)}; layers not listed are ideal."""
    for n, l in layers.items():
        l.dac, l.adc = cfg.get(n, (None, None))


if __name__ == "__main__":
    import time
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, L = load_model(dev); d = Data(8)
    t = time.time(); base = ppl(m, d, dev); print("ideal ppl", round(base, 3), f"{time.time()-t:.1f}s")
    calibrate(m, L, Data(2, split="train"), dev)
    for bits in (8, 6, 4):
        configure(L, {n: (bits, bits) for n in L}); t = time.time()
        print(f"all layers DAC=ADC={bits}: ppl", round(ppl(m, d, dev), 3), f"{time.time()-t:.1f}s")
