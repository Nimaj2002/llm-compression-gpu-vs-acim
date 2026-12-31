"""Create a patched, converter-aware copy of the HARP clone (the clone itself stays untouched).

usage: python make_harp_copy.py <dst>
Env vars understood by the copy:
  HARP_FFN        FFN width of GPT2_small: one int, or 12 comma-separated ints (per block)   [3072]
  HARP_ADC_BITS / HARP_DAC_BITS  converter resolution applied through converter_model.py        [8 / 8]
  HARP_CONV_ADC_SHARE            multiplier on the ADC shares (sensitivity)                     [1.0]
  HARP_PREC                      HARP's own 'precision' (data-movement bytes only)              [8]
  HARP_ACIM_TILES                ACIM num_tiles (chip size)                                     [96]
"""
import re, shutil, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "harp", "repo")
dst = sys.argv[1]
shutil.rmtree(dst, ignore_errors=True)
shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns(".git"))
shutil.copy(os.path.join(HERE, "converter_model.py"), dst)

# 1) per-block FFN widths in GPT2_small
p = os.path.join(dst, "models", "model_trial.py"); s = open(p).read()
i = s.index("def get_model_GPT2_small"); j = s.index("\ndef ", i + 10)
blk = s[i:j]
blk = blk.replace("GPT2s = Model(\"NanoGPT\")",
                  "import os\n    _f = [int(x) for x in os.environ.get('HARP_FFN', '3072').split(',')]\n"
                  "    FFNS = _f * num_blocks if len(_f) == 1 else _f\n    assert len(FFNS) == num_blocks\n    GPT2s = Model(\"NanoGPT\")", 1)
blk = blk.replace("        suf = f\"_b{b}\"\n", "        suf = f\"_b{b}\"\n        FFN = FFNS[b]\n", 1)
n = blk.count("(3072,)") + blk.count("(SL,3072)")
blk = blk.replace("(3072,)", "(FFN,)").replace("(SL,3072)", "(SL,FFN)")
assert "FFN = FFNS[b]" in blk and n == 4, n
open(p, "w").write(s[:i] + blk + s[j:])

# 2) tile count, HARP 'precision', and the converter model applied to the ACIM tile config at import time
p = os.path.join(dst, "nodes", "accelerator_config.py"); s = open(p).read()
s = s.replace('"precision": 8 ', '"precision": int(__import__("os").environ.get("HARP_PREC","8")) ', 1)
old = '"num_tiles": 96,                    #number of tile in the architecture   #mobileBERT'
assert old in s
s = s.replace(old, '"num_tiles": int(__import__("os").environ.get("HARP_ACIM_TILES","96")),                    #number of tile in the architecture   #mobileBERT', 1)
s = s.replace("PMCA_TILE_CONFIG = {", '''import os as _os, converter_model as _cm
_cm.apply_to_tile_config(ACIM_TILE_CONFIG, int(_os.environ.get("HARP_ADC_BITS", "8")), int(_os.environ.get("HARP_DAC_BITS", "8")),
                         _cm.DEFAULT.with_adc_share(float(_os.environ.get("HARP_CONV_ADC_SHARE", "1.0"))))

PMCA_TILE_CONFIG = {''', 1)
open(p, "w").write(s)
print("patched copy at", dst)
