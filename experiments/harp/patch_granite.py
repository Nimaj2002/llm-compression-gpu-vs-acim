"""Add a 'Granite' model (Granite 4.2 3B shape) to a COPY of the HARP repo.
usage: python patch_granite.py /tmp/harp_gr        (the pristine clone in ./repo is never modified)

Model shape (from the HF config): 40 blocks, d_model 2560, 40 heads x 64, FFN 8192 gated (SwiGLU), vocab 100352.
Environment variables read at run time (all optional):
  HARP_FFN     FFN hidden width            (default 8192)
  HARP_BLOCKS  number of transformer blocks (default 40)
  HARP_ACIM_TILES  chip size in ACIM tiles (default 96, GPT-2's chip; each tile has 8 tiers)
  HARP_PREC    ACIM 'precision' field      (default 8; only changes data-movement bytes in HARP)

Approximations (stated in the report):
  * Q,K,V fused in one fc (2560 -> 2560+512+512): same weight tiles as the real GQA layer.
  * gate and up fused in one fc (2560 -> 2F); the SiLU is modelled with HARP's 'gelu' op on F values,
    the gate*up product with an element-wise 'residual' op.
  * HARP's attention op has no grouped-query option, so the KV cache is that of 40 heads, not 8
    (overestimates KV traffic / SRAM by 5x, does not change tile count).
"""
import re, sys, pathlib

root = pathlib.Path(sys.argv[1])
def sub(path, old, new, count=1):
    p = root / path
    t = p.read_text(encoding="utf-8")
    assert old in t, f"anchor not found in {path}: {old[:60]!r}"
    p.write_text(t.replace(old, new, count), encoding="utf-8")

# on-chip SRAM size knob (HARP_SRAM_TILES, 1 MiB per tile; default 8). Without it, once the attention
# cache outgrows 8 MiB HARP moves it to DRAM and later blocks run ~14x slower (a step, not a trend).
if "HARP_SRAM_TILES" not in (root / "nodes/accelerator_config.py").read_text(encoding="utf-8"):
    sub("nodes/accelerator_config.py", '"power": 0.00545,           #power in W\n    "num_tiles": 8',
        '"power": 0.00545,           #power in W\n    "num_tiles": int(__import__("os").environ.get("HARP_SRAM_TILES", 8))')

if "get_model_Granite" in (root / "models/model_trial.py").read_text(encoding="utf-8"):
    print("already patched", root)
    sys.exit(0)

# 1) CLI choice
sub("utils/config.py", "'T5_decoder', 'ALBERT_B']", "'T5_decoder', 'ALBERT_B', 'Granite']")

# 2) model definition
GRANITE_FN = '''

def get_model_Granite(num_blocks=40, SL=512, d_model=2560, d_ff=8192, num_heads=40, d_head=64, vocab=100352):
    import os
    d_ff = int(os.environ.get("HARP_FFN", d_ff))
    num_blocks = int(os.environ.get("HARP_BLOCKS", num_blocks))
    kv = 8 * d_head                                   # 8 KV heads (GQA)
    M = Model("Granite")
    emb = Layer("emb_word", "embedding", (SL,), (d_model,))
    res0 = Layer("residual0", "residual", (d_model,), (d_model,))
    M.add_layer(emb, [])
    M.add_layer(res0, [emb.name])
    prev = res0.name
    for b in range(num_blocks):
        s = f"_b{b}"
        ln1  = Layer(f"layernorm1{s}", "layernorm", (SL, d_model), (SL, d_model))
        qkv  = Layer(f"fc1{s}", "fc", (d_model,), (d_model + 2 * kv,))
        att  = Layer(f"atten{s}", "atten", (SL, d_head), (SL, d_head * num_heads))
        o    = Layer(f"fc2{s}", "fc", (d_model,), (d_model,))
        r1   = Layer(f"residual1{s}", "residual", (d_model,), (d_model,))
        ln2  = Layer(f"layernorm2{s}", "layernorm", (SL, d_model), (SL, d_model))
        gu   = Layer(f"fc3{s}", "fc", (d_model,), (2 * d_ff,))
        act  = Layer(f"gelu{s}", "gelu", (SL, d_ff), (SL, d_ff))
        mul  = Layer(f"residual3{s}", "residual", (d_ff,), (d_ff,))
        dn   = Layer(f"fc4{s}", "fc", (d_ff,), (d_model,))
        r2   = Layer(f"residual2{s}", "residual", (d_model,), (d_model,))
        M.add_layer(ln1, [prev]);        M.add_layer(qkv, [ln1.name])
        M.add_layer(att, [qkv.name]);    M.add_layer(o, [att.name])
        M.add_layer(r1, [o.name, prev]); M.add_layer(ln2, [r1.name])
        M.add_layer(gu, [ln2.name]);     M.add_layer(act, [gu.name])
        M.add_layer(mul, [act.name, gu.name])
        M.add_layer(dn, [mul.name]);     M.add_layer(r2, [dn.name, r1.name])
        prev = r2.name
    lnf  = Layer("layernorm3_b0", "layernorm", (SL, d_model), (SL, d_model))
    head = Layer("fc5_b0", "fc", (d_model,), (vocab,))
    M.add_layer(lnf, [prev]);  M.add_layer(head, [lnf.name])
    return M, SL, num_blocks
'''
p = root / "models/model_trial.py"
p.write_text(p.read_text(encoding="utf-8") + GRANITE_FN, encoding="utf-8")

# 3) main.py dispatch (treated like GPT-2: autoregressive decoder)
sub("main.py", '    elif MODEL == "T5_encoder":',
    '    elif MODEL == "Granite":\n'
    '        model_i, SL, num_blocks = get_model_Granite(num_blocks=40, SL=SL_ARG)\n'
    '        PREFILL_SIZE = PREFILL_SIZE + SL\n'
    '    elif MODEL == "T5_encoder":')
sub("main.py", 'if MODEL in ["NanoGPT","GPT2_small", "T5_decoder"] and AUTOREGRESSIVE',
    'if MODEL in ["NanoGPT","GPT2_small", "Granite", "T5_decoder"] and AUTOREGRESSIVE')

# 4) SRAM sizing treats Granite like GPT-2
sub("utils/useful_funct.py", "elif model_name in ['NanoGPT', \"GPT2_small\"]:",
    "elif model_name in ['NanoGPT', \"GPT2_small\", \"Granite\"]:")

# 5) env-var knobs for chip size and precision
sub("nodes/accelerator_config.py", '"num_tiles": 96,', '"num_tiles": int(__import__("os").environ.get("HARP_ACIM_TILES", 96)),')
sub("nodes/accelerator_config.py", '"precision": 8 ', '"precision": int(__import__("os").environ.get("HARP_PREC", 8)) ')
print("patched", root)
