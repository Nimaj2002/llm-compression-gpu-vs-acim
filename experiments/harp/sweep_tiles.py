"""Right-size the ACIM array: smallest num_tiles (8 tiers each) that holds each pruned model (precision fixed at 8)."""
import csv, os, itertools, sys
sys.argv = sys.argv[:1]
import sweep
from concurrent.futures import ThreadPoolExecutor
CFG = [(3072, 82), (2304, 76), (1536, 64), (768, 58)]   # ceil(tiles_used/8) from harp_sweep.csv
def run(c):
    ffn, t = c
    os.environ["HARP_ACIM_TILES"] = str(t)
    r = sweep.run((ffn, 8)); r["num_tiles_cfg"] = t; return r
if __name__ == "__main__":
    # env var is process-wide: run sequentially to keep each run's value correct
    rows = [run(c) for c in CFG]
    with open(os.path.join(sweep.OUT, "harp_rightsized.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
