# HARP exploration — findings (GPT-2 small, autoregressive)

Repo: `github.com/ibm/harp` (cloned to `repo/`, untouched). Runs used a patched copy (`/tmp/harp_repo`) where two env vars were added:
`HARP_FFN` (FFN hidden width in `models/model_trial.py::get_model_GPT2_small`), `HARP_PREC` (ACIM `precision`), `HARP_ACIM_TILES` (ACIM `num_tiles`).
Command: `main.py --model GPT2_small --autoregressive true --prefill_size 128 --chunk_size_d 1 --flash_attention true` (README example, TABLE III architecture: 96 ACIM tiles × 8 tiers, 12 PMCA_RED, 20 PMCA, 8 MiB SRAM).
Scripts: `sweep.py`, `sweep_tiles.py`. Raw numbers: `results/harp_sweep.csv`, `results/harp_rightsized.csv`.
Runtime: ~46 s/run on native Linux disk (254 s from `/mnt/c`: copy the repo to `/tmp` first).

## 1. HARP has NO explicit ADC/DAC model
`nodes/accelerator_config.py` ACIM tile parameters: `tile_rows/cols=512`, `num_tiers=8`, `integration_time=350 ns`, `power=0.07 W`, `area=1.5 mm²`, PPU (`n_ppus=8`, `ppu_lat_initial=3`, `power_ppu`), and
`"precision": 8   # input/output precision (DAC/PPU out)`.
- Converter cost is **folded into** the fixed tile numbers (integration time, power, area). There is no ADC/DAC resolution, energy, latency or area parameter.
- `precision` is used only for **data-movement sizes**: `cost_models.py:197,217,225,265` (bytes over link/DDR), `scheduler.py:394-410` (Q/K/V bytes), `useful_funct.py:151-173` (SRAM sizing). It does **not** change tile latency, tile energy, or tile count.

## 2. Precision sweep (what HARP's knob actually does) — FFN 3072, 96 tiles
| bits | latency ms | total energy mJ | analog energy mJ | area mm² | ACIM tiles used | SRAM MiB |
|---|---|---|---|---|---|---|
| 8 | 57.37 | 15.95 | 1.807 | 156.4 | 654 | 6.75 |
| 6 | 57.16 | 15.80 | 1.807 | 155.1 | 654 | 5.06 |
| 4 | 56.95 | 15.65 | 1.807 | 152.6 | 654 | 3.38 |
8→4 bits: latency −0.7 %, energy −1.9 %, area −2.4 % (only from fewer SRAM tiles), **analog energy and tile count unchanged**.

## 3. FFN pruning (fewer tiles) — precision 8, fixed 96-tile chip
| FFN width | latency ms | total energy mJ | analog energy mJ | ACIM tiles used | area mm² |
|---|---|---|---|---|---|
| 3072 | 57.37 | 15.95 | 1.807 | 654 | 156.4 |
| 2304 | 57.28 | 15.76 | 1.618 | 606 | 156.4 |
| 1536 | 56.20 | 15.35 | 1.396 | 510 | 156.4 |
| 768  | 55.62 | 15.12 | 1.268 | 462 | 156.4 |
75 % FFN pruning: tiles used −29 %, analog energy −30 %, latency −3 %, total energy −5 %, **area 0 % (fixed provisioned chip)**.

## 4. Right-sized chip (num_tiles = ceil(tiles_used / 8)), precision 8
| FFN width | ACIM tiles (cfg) | latency ms | total energy mJ | area mm² |
|---|---|---|---|---|
| 3072 | 82 | 57.37 | 16.03 | 135.4 |
| 2304 | 76 | 57.28 | 15.85 | 126.4 |
| 1536 | 64 | 56.20 | 15.35 | 108.4 |
| 768  | 58 | 55.62 | 15.10 | 99.4 |
Pruning 75 % of the FFN lets the chip shrink 135.4 → 99.4 mm² (**−27 %**) at unchanged-to-slightly-better latency. Area is the real "fewer tiles" payoff in HARP.
(Oddity not investigated: analog energy at 82 tiles (1.89 mJ) is slightly higher than at 96 tiles (1.81 mJ).)

## 5. Why the effects are small: the digital side dominates
Baseline breakdown: ACIM busy 3.2 ms (5.5 % util) vs digital accelerators 53.4 ms (93 % util); energy: digital 85 %, ACIM 11 %, DDR 3.7 %. Attention/KV, LayerNorm, GeLU run on PMCA cores, so neither fewer bits nor fewer FFN tiles can change latency much.

## Consequences for the project
1. **The proposal's DAC/ADC paragraph is wrong for HARP as written** ("HARP's outputs show…"). HARP gives a *data-movement-only* precision effect. Converter cost must come from **our own analytic overlay on top of HARP outputs**, clearly labelled as an assumption: split tile power/area/integration time into converter vs array shares, scale the converter share with bits (ADC energy/area ∝ 2^N, SAR latency ∝ N cycles), report a sensitivity over the converter share (e.g. 20 / 50 / 80 %). HARP itself is then used for tile counts, schedule and the digital side.
2. Reframe the HARP result: *fewer tiles* → smaller area and 30 % lower analog energy; *fewer bits (as HARP models them)* → ~2 % energy. Latency barely moves either way, same as the GPU. The honest headline is "on both platforms GPT-2 small decode is dominated by non-matmul/overhead, so compression mostly buys memory/area, not speed".
3. Unverified: what "Total latency" 57 ms represents (one decode step vs. a whole sequence) — `main.py` adds `SL` to `--prefill_size` for decoders; use **relative** changes only until read in detail. Absolute HARP numbers are estimates from a model (ST 28 nm assumptions in the config), not measurements.
4. Only one workload setting was run (prefill 128, flash attention on, chunk 1). Pruning here only changes the FFN FC layers; attention and embeddings are unchanged. Quantization of weights does not enter HARP at all (analog weights are fixed-precision conductances) — only the DAC/ADC/IO precision does.
