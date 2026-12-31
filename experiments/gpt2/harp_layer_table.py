"""Extract HARP's per-layer (latency, power) at 8-bit converters for GPT2_small at several FFN widths -> results/harp_layer_table.csv
HARP layer names: fc1=qkv, fc2=attn proj, fc3=FFN up, fc4=FFN down, fc5=lm_head, residual* = PPU-only (not matrix layers)."""
import os, re, shutil, subprocess, tempfile, csv, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "harp"))
from sweep import ARGS
PY = os.environ.get("HARP_PY", "/tmp/harpvenv/bin/python"); SRC = os.environ.get("HARP_COPY", "/tmp/harp_cd")
def go(ffn):
    d = tempfile.mkdtemp(); shutil.copytree(SRC, d, dirs_exist_ok=True)
    p = subprocess.run([PY, "main.py", *ARGS], cwd=d, env={**os.environ, "HARP_FFN": str(ffn)}, capture_output=True, text=True)
    E = float(re.search(r"^Analog energy:\s+([\d.]+)", p.stdout, re.M).group(1))
    t = open(f"{d}/outputs/AnalogLayerMapping/GPT2_small_AnalogLayerMappingSummary_latency_opt.txt").read(); rows = []
    for blk in t.split("Layer: ")[1:]:
        n = blk.split("\n")[0].strip(); b = re.match(r"(\w+?)(?:_b(\d+))?$", n)
        rows.append(dict(ffn=ffn, layer=n, kind=b.group(1), block=b.group(2), latency_ms=float(re.search(r"^  Latency: ([\d.e-]+) ms", blk, re.M).group(1)),
                         power_W=float(re.search(r"^  Estimated Power: ([\d.]+) W", blk, re.M).group(1)),
                         ppu_power_W=float(re.search(r"^  PPU Power: ([\d.]+)", blk, re.M).group(1)) if re.search(r"^  PPU Power", blk, re.M) else None, harp_analog_mJ=E))
    shutil.rmtree(d, ignore_errors=True); return rows
if __name__ == "__main__":
    with ThreadPoolExecutor(2) as ex: R = [r for rs in ex.map(go, [3072, 2304, 1536, 768]) for r in rs]
    with open(os.path.join(HERE, "results", "harp_layer_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
    print(len(R), "rows")
