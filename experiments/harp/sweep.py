"""HARP sweep: GPT2_small decode, FFN width x ACIM 'precision'.
Runs on a patched COPY of the repo (HARP_SRC) so the original clone stays untouched.
Patches (env-var driven): models/model_trial.py FFN width (HARP_FFN), nodes/accelerator_config.py precision (HARP_PREC).
usage: python sweep.py  (needs the HARP venv python in PY)
"""
import os, re, shutil, subprocess, sys, csv, itertools, tempfile
from concurrent.futures import ThreadPoolExecutor

PY = "/tmp/harpvenv/bin/python"
SRC = "/tmp/harp_repo"                       # patched copy of ./repo
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FFNS, PRECS = [3072, 2304, 1536, 768], [8, 6, 4]
ARGS = ["--model", "GPT2_small", "--autoregressive", "true", "--prefill_size", "128",
        "--chunk_size_d", "1", "--flash_attention", "true"]
PAT = {
    "latency_ms": r"=== Total latency: ([\d.]+) ms",
    "analog_energy_mJ": r"^Analog energy:\s+([\d.]+)",
    "digital_energy_mJ": r"^Digital Accelerators energy:\s+([\d.]+)",
    "total_energy_mJ": r"^Total energy:\s+([\d.]+)",
    "avg_power_W": r"^Total avg power:\s+([\d.]+)",
    "area_mm2": r"^Total area:\s+([\d.]+)",
    "acim_tiles_single_tier": r"^Total ACIM tiles used for single tier:\s+(\d+)",
    "acim_tiles_used": r"^Total ACIM tiles used:\s+(\d+)",
    "sram_MiB": r"^Total SRAM usage: ([\d.]+)",
    "tdp_W": r"^TDP:\s+([\d.]+)",
    "throughput_inf_s": r"^Throughput: ([\d.]+)",
    "link_energy_mJ": r"^Link\s+Energy: ([\d.]+)",
    "ddr_energy_mJ": r"^DDR\s+Energy: ([\d.]+)",
    "acim_busy_ms": r"^\s+ACIM\s+: ([\d.]+) ms",
    "link_busy_ms": r"^\s+Link\s+: ([\d.]+) ms",
}

def run(cfg):
    ffn, prec = cfg
    d = tempfile.mkdtemp(prefix=f"harp_{ffn}_{prec}_")
    shutil.copytree(SRC, d, dirs_exist_ok=True)
    env = {**os.environ, "HARP_FFN": str(ffn), "HARP_PREC": str(prec)}
    p = subprocess.run([PY, "main.py", *ARGS], cwd=d, env=env, capture_output=True, text=True)
    txt = p.stdout
    row = {"ffn_width": ffn, "precision_bits": prec, "returncode": p.returncode}
    for k, pat in PAT.items():
        m = re.search(pat, txt, re.M)
        row[k] = float(m.group(1)) if m else None
    shutil.rmtree(d, ignore_errors=True)
    print(row, flush=True)
    return row

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        rows = list(ex.map(run, itertools.product(FFNS, PRECS)))
    with open(os.path.join(OUT, "harp_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", OUT)
