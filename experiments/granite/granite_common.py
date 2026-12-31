"""Shared helpers: Granite 4.2 3B, quantization (INT8 / NF4) x structured FFN sparsity, GPU benchmarks.
Quantization = bitsandbytes (weights). Sparsity = structured FFN pruning (gate/up rows + down columns removed by L1
importance), recovered with a short LoRA fine-tune on WikiText-2. Every variant gets the same recipe."""
import csv, gc, math, os, statistics, threading, time
import torch, torch.nn.functional as F

MODEL_ID = os.environ.get("GRANITE_ID", "ibm-granite/granite-4.2-3b")
CTX = 1024                                   # perplexity window
EVAL_WINDOWS = 40                            # held-out WikiText-2 test windows (40 x 1024 tokens)
LORA = dict(steps=500, bs=4, seq=512, lr=2e-4, r=16, alpha=32, seed=0)     # identical for pruned models and the dense control
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
CUDA = torch.cuda.is_available()


def sync():
    if CUDA: torch.cuda.synchronize()


def free():
    gc.collect()
    if CUDA: torch.cuda.empty_cache()


def load_ids(tok, split):
    from datasets import load_dataset
    tok.model_max_length = 10 ** 9           # silence the long-sequence warning; we window ourselves
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")[split]
    return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]


@torch.no_grad()
def perplexity(model, ids, n_windows=EVAL_WINDOWS, ctx=CTX, bs=2):
    dev = next(model.parameters()).device
    n = min(n_windows, len(ids) // ctx)
    w = ids[: n * ctx].view(n, ctx)
    nll = cnt = 0
    for i in range(0, n, bs):
        x = w[i:i + bs].to(dev)
        lg = model(x).logits[:, :-1].float()
        nll += F.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="sum").item()
        cnt += x[:, 1:].numel()
    return math.exp(nll / cnt)


def load_model(path, mode="fp16"):
    """mode: fp16 | int8 | nf4. `path` = hub id or a local directory saved with save_pretrained (any FFN width)."""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw = dict(torch_dtype=torch.float16 if CUDA else torch.float32)
    if CUDA: kw["device_map"] = {"": 0}
    if mode == "int8": kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif mode == "nf4": kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    return AutoModelForCausalLM.from_pretrained(path, **kw).eval()


def count_params_B(cfg):
    d, f, L, v = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size
    hd = d // cfg.num_attention_heads
    per = 2 * d * d + 2 * d * cfg.num_key_value_heads * hd + 3 * d * f
    return (L * per + 2 * v * d) / 1e9      # untied embeddings + lm_head; norms ignored


@torch.no_grad()
def prune_ffn(model, keep, calib=None):
    """Structured sparsity: keep the `keep` most important hidden units of every block's gated MLP; physically shrinks the layers.
    calib=None : importance(j) = L1(gate row j) + L1(up row j) + L1(down column j)   (weights only; broke Granite at <=50% kept)
    calib=ids  : importance(j) = mean|activation of unit j| * L1(down column j)       (activation-aware; protects the outlier units)"""
    stats = None
    if calib is not None:
        stats = [torch.zeros(blk.mlp.down_proj.in_features, device=next(model.parameters()).device) for blk in model.model.layers]
        def _acc(i):
            def hook(m, a):                                       # must return None: a returned value would REPLACE the layer input
                stats[i].add_(a[0].detach().float().abs().sum((0, 1)))
            return hook
        hs = [blk.mlp.down_proj.register_forward_pre_hook(_acc(i)) for i, blk in enumerate(model.model.layers)]
        n = 0
        with torch.no_grad():
            for k in range(0, len(calib) - 512, 512):
                model(calib[k:k + 512][None].to(next(model.parameters()).device)); n += 512
                if n >= 8 * 512: break
        for h in hs: h.remove()
    for i, blk in enumerate(model.model.layers):
        g, u, d = blk.mlp.gate_proj, blk.mlp.up_proj, blk.mlp.down_proj
        if stats is None: score = g.weight.float().abs().sum(1) + u.weight.float().abs().sum(1) + d.weight.float().abs().sum(0)
        else: score = stats[i] * d.weight.float().abs().sum(0)
        idx = score.topk(keep).indices.sort().values
        g.weight = torch.nn.Parameter(g.weight.data[idx].clone(), requires_grad=False); g.out_features = keep
        u.weight = torch.nn.Parameter(u.weight.data[idx].clone(), requires_grad=False); u.out_features = keep
        d.weight = torch.nn.Parameter(d.weight.data[:, idx].clone(), requires_grad=False); d.in_features = keep
    model.config.intermediate_size = keep
    return model


def lora_recover(model, train_ids, steps=None, log=50):
    """LoRA fine-tune (fp16 autocast, grad checkpointing) on WikiText-2 train, then merge the adapters into the weights."""
    from peft import LoraConfig, get_peft_model
    c = dict(LORA); steps = steps or c["steps"]
    dev = next(model.parameters()).device
    torch.manual_seed(c["seed"])
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    pm = get_peft_model(model, LoraConfig(r=c["r"], lora_alpha=c["alpha"], lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM"))
    params = [p for p in pm.parameters() if p.requires_grad]
    for p in params: p.data = p.data.float()                       # adapters in fp32 so the grad scaler works
    opt = torch.optim.AdamW(params, lr=c["lr"], weight_decay=0.0)
    warm = 20
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=CUDA)
    g = torch.Generator().manual_seed(c["seed"]); N = len(train_ids) - c["seq"] - 1
    pm.train(); t0 = time.time(); run = []; bad = 0
    for step in range(steps):
        i = torch.randint(0, N, (c["bs"],), generator=g)
        x = torch.stack([train_ids[j:j + c["seq"]] for j in i]).to(dev)
        with torch.autocast("cuda" if CUDA else "cpu", dtype=torch.float16 if CUDA else torch.bfloat16, enabled=CUDA):
            loss = pm(input_ids=x, labels=x).loss
        if not torch.isfinite(loss):                                  # fp16 overflow: skip this batch instead of poisoning the adapters
            bad += 1; opt.zero_grad(set_to_none=True); sched.step(); continue
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        run.append(loss.item())
        if (step + 1) % log == 0:
            print(f"  step {step + 1}/{steps} loss {sum(run[-log:]) / log:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"  skipped (non-finite) batches: {bad}/{steps}", flush=True)
    model = pm.merge_and_unload()
    model.gradient_checkpointing_disable(); model.config.use_cache = True
    return model.eval()


class PowerSampler:
    """GPU board power via NVML (50 ms), integrated to joules. Returns zeros if NVML is unavailable."""
    def __init__(self):
        try:
            import pynvml; pynvml.nvmlInit(); self.n = pynvml; self.h = pynvml.nvmlDeviceGetHandleByIndex(0); self.ok = True
        except Exception:
            self.ok = False

    def start(self):
        self.t, self.p, self.run = [], [], True
        def loop():
            while self.run:
                self.t.append(time.perf_counter()); self.p.append(self.n.nvmlDeviceGetPowerUsage(self.h) / 1000); time.sleep(0.05)
        if self.ok: self.th = threading.Thread(target=loop, daemon=True); self.th.start()

    def stop(self):
        if not self.ok: return 0.0, 0.0
        self.run = False; self.th.join()
        if len(self.t) < 2: return 0.0, 0.0
        e = sum((self.t[i + 1] - self.t[i]) * (self.p[i] + self.p[i + 1]) / 2 for i in range(len(self.t) - 1))
        return e, e / (self.t[-1] - self.t[0])


def _gen(model, x, n):
    sync(); t = time.perf_counter()
    model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0)
    sync(); return time.perf_counter() - t


def bench(model, prompt, runs=5):
    """Decode speed for batch 1 (128 new tokens) and batch 8 (64 new tokens), 128-token prompt.
    decode ms/token = (time(n tokens) - time(1 token)) / (n - 1); energy = board joules per generated token (incl. prefill)."""
    out, ps = {}, PowerSampler()
    if CUDA: torch.cuda.reset_peak_memory_stats()
    for bs, n in ((1, 128), (8, 64)):
        x = prompt.repeat(bs, 1).to(next(model.parameters()).device)
        for _ in range(2): _gen(model, x, 8)
        t1 = statistics.median(_gen(model, x, 1) for _ in range(runs))
        ps.start(); tn = [_gen(model, x, n) for _ in range(runs)]; e, pw = ps.stop()
        dec = (statistics.median(tn) - t1) / (n - 1)
        out.update({f"prefill_ms_bs{bs}": 1e3 * t1, f"decode_ms_bs{bs}": 1e3 * dec, f"tok_per_s_bs{bs}": bs / dec,
                    f"j_per_tok_bs{bs}": e / (runs * n * bs), f"power_w_bs{bs}": pw})
    out["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9 if CUDA else 0.0
    return out


def log_row(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row)); 
        if new: w.writeheader()
        w.writerow(row)


def done(path, config):
    return os.path.exists(path) and any(r["config"] == config for r in csv.DictReader(open(path)))


def evaluate_variant(path, mode, name, ffn, finetuned, test_ids, prompt, csv_path, runs=5):
    """Load `path` in `mode`, measure perplexity + speed/memory/energy, append one CSV row."""
    m = load_model(path, mode)
    row = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), gpu=torch.cuda.get_device_name(0) if CUDA else "cpu", config=f"{name}_{mode}", weights=mode,
               ffn_width=ffn, finetuned=finetuned, params_B=round(count_params_B(m.config), 3), weights_gb=round(m.get_memory_footprint() / 1e9, 3))
    row["ppl"] = round(perplexity(m, test_ids), 3)
    row.update({k: round(v, 4) for k, v in bench(m, prompt, runs).items()})
    log_row(csv_path, row); print(row, flush=True)
    del m; free()
    return row
