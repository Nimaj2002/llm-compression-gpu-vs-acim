"""Run the converter-aware HARP copy for a list of configs (parallel), return/save parsed metrics.
Each config: dict(ffn=[...12 ints] or int, adc=int, dac=int, share=float, tiles=int|None)."""
import os, re, sys, shutil, subprocess, tempfile, csv
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "harp"))
from sweep import PAT, ARGS            # same metric regexes / HARP command as the baseline sweep

PY = os.environ.get("HARP_PY", "/tmp/harpvenv/bin/python")
COPY = os.environ.get("HARP_COPY", "/tmp/harp_cd")          # made by make_harp_copy.py


def run_one(cfg):
    ffn = cfg.get("ffn", 3072)
    ffn_s = ",".join(map(str, ffn)) if isinstance(ffn, (list, tuple)) else str(ffn)
    env = {**os.environ, "HARP_FFN": ffn_s, "HARP_ADC_BITS": str(cfg.get("adc", 8)), "HARP_DAC_BITS": str(cfg.get("dac", 8)),
           "HARP_CONV_ADC_SHARE": str(cfg.get("share", 1.0)), "HARP_ACIM_TILES": str(cfg.get("tiles") or 96)}
    d = tempfile.mkdtemp(prefix="hcd_"); shutil.copytree(COPY, d, dirs_exist_ok=True)
    p = subprocess.run([PY, "main.py", *ARGS], cwd=d, env=env, capture_output=True, text=True)
    row = {"ffn": ffn_s if "," in ffn_s else int(ffn_s), "adc": cfg.get("adc", 8), "dac": cfg.get("dac", 8),
           "share": cfg.get("share", 1.0), "tiles_cfg": cfg.get("tiles") or 96, "rc": p.returncode}
    for k, pat in PAT.items():
        m = re.search(pat, p.stdout, re.M); row[k] = float(m.group(1)) if m else None
    if p.returncode: row["err"] = p.stderr[-300:]
    shutil.rmtree(d, ignore_errors=True)
    return row


def run_many(cfgs, workers=3, out=None):
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(run_one, cfgs))
    if out:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    return rows


if __name__ == "__main__":
    cfgs = [dict(adc=a, dac=d) for a, d in [(8, 8), (6, 8), (4, 8), (8, 6), (8, 4), (4, 4)]]
    cfgs.append(dict(ffn=[3072] * 4 + [1536] * 4 + [768] * 4, adc=8, dac=8))        # non-uniform per-block FFN works?
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for r in run_many(cfgs, out=os.path.join(HERE, "results", "harp_converter_check.csv")):
        print({k: r[k] for k in ("ffn", "adc", "dac", "rc", "latency_ms", "analog_energy_mJ", "total_energy_mJ", "area_mm2", "acim_tiles_used") if k in r})
