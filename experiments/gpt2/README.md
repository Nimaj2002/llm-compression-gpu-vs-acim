# Converter-aware analog co-design for GPT-2 small (HARP + per-layer ADC/DAC search)

**Question:** on analog in-memory computing, does *fewer bits* (ADC/DAC precision, chosen per layer) or *fewer tiles* (structured FFN pruning) save more, and what does it cost in perplexity?

## Pipeline (all code here; HARP clone is `../harp/repo`, untouched)
| Step | File | What |
|---|---|---|
| 1 | `converter_model.py` | ADC/DAC power/area/time vs bits (every share/exponent is an **assumption**, exposed as parameters) |
| 2 | `make_harp_copy.py`, `harp_runs.py` | patched copy of HARP: converter model applied to the ACIM tile config, per-block FFN widths, tile count |
| 3 | `harp_layer_table.py`, `cost_model.py` | per-layer analog energy/area from HARP's own per-layer numbers; **matches HARP's analog energy to <0.1 % at all uniform converter settings**, 0.1–5 % across FFN widths |
| 4 | `analog_sim.py` | PyTorch DAC/ADC simulator: 512-row tiles, per-token DAC/ADC ranging, `lm_head` outlier clipping (weight noise NOT modelled) |
| 5 | `sensitivity.py` | one-at-a-time delta log-ppl per layer (49 layers x ADC/DAC x {6,5,4} bits), 8 windows |
| 6 | `search.py` | exact DP (multiple-choice knapsack): min analog energy s.t. delta log-ppl budget; **re-measured on held-out text** |
| 7 | `finetune_cpu.py`, `combined.py` | short CPU fine-tune of 50 %-FFN-pruned model; dense vs pruned x uniform/mixed converters |

Environment: HARP in a py3.12 venv (`uv`), simulator in a CPU-torch venv. Copy the HARP repo to a native Linux disk first (runs 5x faster than from `/mnt/c`).

## Results (Kaggle T4 run: held-out WikiText-2 windows 32-63, 32 x 1024 tokens; cost = analog ACIM only)
Sensitivities: 32 windows. Pruned model and dense control: same 1-epoch fine-tune recipe (592 steps, bs 8, seq 512). Mixes are searched on each model's own sensitivities and re-measured on disjoint text. Raw: `results/combined.csv`, `combined.png`.

| variant / converters | ppl | analog energy | analog area | tiles |
|---|---|---|---|---|
| dense pretrained, uniform 8/8 | 30.9 | 1.00x | 1.00x | 654 |
| dense pretrained, mix (budget 0.05) | 33.6 | 0.75x | 0.87x | 654 |
| dense pretrained, uniform 6/6 | 57.0 | 0.61x | 0.79x | 654 |
| **dense fine-tuned control**, uniform 8/8 | 22.7 | 1.00x | 1.00x | 654 |
| dense fine-tuned control, mix (0.02) | 23.4 | 0.81x | 0.90x | 654 |
| dense fine-tuned control, mix (0.05) | 24.1 | 0.75x | 0.87x | 654 |
| dense fine-tuned control, mix (0.2) | 30.4 | 0.68x | 0.83x | 654 |
| dense fine-tuned control, uniform 6/6 | 30.4 | 0.61x | 0.79x | 654 |
| pruned 50 % FFN, uniform 8/8 | 43.8 | 0.77x | 0.78x | 510 |
| pruned 50 % FFN, mix (0.05) | 46.7 | 0.63x | 0.70x | 510 |
| pruned 50 % FFN, mix (0.2) | 52.0 | 0.56x | 0.66x | 510 |

**Headline (this model, these assumptions): against a properly fine-tuned dense control, converter precision beats pruning.** Fine-tuning on WikiText-2 helps the dense model itself (30.9 -> 22.7), so the fair reference for the pruned model (ideal ppl 40.8 after the same fine-tune) is the control at 21.7, not the pretrained model: 50 % FFN pruning costs ~1.9x perplexity. The control with uniform 6/6 converters (ppl 30.4, 0.61x energy, 0.79x area) is better than pruned 8/8 (ppl 43.8, 0.77x energy, 0.78x area) in perplexity and energy and ties it in area. Pruning still gives the smallest area per configuration (0.66-0.78x vs 0.79-1.0x) and, stacked with mixes, the lowest energy (0.56x), but only at ppl >= 44-52 where the dense control with converter mixes is at ppl 24-30.
Per-layer sensitivity is very uneven: `lm_head` ADC dominates while the median layer barely notices 6 bits; `lm_head` is also 198 of 654 tiles. Uniform 5 bit or lower breaks the model.
Per-layer mixes beat uniform 6-bit only in the small-loss regime (ppl +1 to +10 %); at ppl ~30 on the control, uniform 6/6 matches the 0.2-budget mix.

## Converter-assumption sweep (`share_sweep.py`, results/share_sweep.csv)
Perplexities are measured and independent of the cost assumptions; only costs are re-evaluated. Matched-quality rule: cheapest dense (pretrained, not the fine-tuned control) config at least as accurate as pruned-8-bit vs pruned-8-bit; the sweep was run on the Kaggle search results. Against the fine-tuned control the dense side is better still.
* **Area: pruning wins under 10/10 assumption sets** (robust).
* **Energy: converter mixes win under 7/10**; pruning wins when converters are cheap. Break-even: **ADC ~30 % of tile power** (default assumption 50 %); below that, pruning saves more analog energy. The energy claim is therefore conditional on that number, which HARP does not provide and I have not measured.

## Validation of the tools
* `test_sim.py`: 16-bit converters reproduce float; quantisation noise falls 6.0-6.7 dB/bit (ADC and DAC); 512-row tiling changes the result as expected; top-k quantile helper correct.
* `cost_model.py`: reproduces HARP analog energy <0.1 % at uniform converter settings, area exactly, tile counts exactly; FFN-width errors 0.1-5 %.
* AIHWKit cross-check (`aihwkit_check.py`): **not run** - no AIHWKit result came back from Kaggle and it has no wheel for the local Python. The script is untested; treat the accuracy numbers as simulator-only.

## GPU part (Kaggle): `codesign_kaggle.ipynb` - DONE
Ran on a T4 (about 1.5-2 h); results copied into `results/`. Local CPU-only versions of the earlier runs: `combined_cpu.*`, `sens_dense.csv`, `search_dense.csv`.

## Limits you must state
* **Analog energy is ~11 % of HARP's total system energy** (digital PMCA dominates, 85 %). A 30 % analog saving is ~3 % of total energy; latency barely moves (<3 %). Everything here is about the ACIM part.
* Converter shares / scaling laws are assumptions, not measurements (HARP has no converter model: its `precision` only changes data-movement bytes). The energy conclusion depends on them (sweep above).
* The accuracy simulator is mine (converter effects only), not AIHWKit: no weight noise/drift. Results do not transfer to a noisy-weight chip.
* Additive sensitivity under-predicts damage at larger budgets (measured delta ~2.3x predicted for mixes at budgets >= 0.05; at ppl ~57 uniform 6-bit beats the mix). Mixes win in the small-loss regime only.
* Pruned model and control share a 1-epoch (592-step) fine-tune; a longer or distillation-based recovery would shrink the pruning gap (ppl 40.8 vs 21.7), so the conclusion is for this recipe. Only one pruning method (L1 importance, uniform 50 %).
* one HARP workload (prefill 128, flash attention, chunk 1); per-layer-converter chip is a heterogeneous-tile assumption.
