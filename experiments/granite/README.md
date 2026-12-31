# Granite 4.2 3B: quantization x structured sparsity on a GPU

Model: `ibm-granite/granite-4.2-3b` (3.66 B params, 40 layers, d=2560, gated FFN 8192, GQA 40/8, vocab 100352).
Goal: does a bigger model show a *visible* effect from quantization and sparsity, each alone and combined?

| Notebook | Runs | Kaggle time (estimate) |
|---|---|---|
| `01_dense_quantization.ipynb` | dense FP16 / INT8 / NF4, plus a dense + LoRA control | 1.5-2 h |
| `02_pruning_and_combined.ipynb` | FFN pruned to 6144 / 4096 / 2048 + LoRA recovery, each in FP16 (sparsity only), INT8, NF4 (combined) | 3-4 h |
| `03_summary.ipynb` | table + plots of everything vs dense FP16 (no GPU) | 1 min |

`granite_common.py` is embedded in notebooks 1 and 2 (`%%writefile`), so **no dataset upload is needed**.

## How to run
1. Kaggle: new notebook, File -> Import Notebook, choose the `.ipynb`. Settings: **Accelerator = GPU T4 x2**, **Internet = ON**.
2. Run all cells top to bottom (notebook 1 first). Results append to `results/*.csv` after every variant; re-running skips finished ones.
3. Download the `granite3b_*_results.zip` printed at the end, unzip into this folder's `results/`.
4. Run `03_summary.ipynb` (locally with pandas+matplotlib, or on Kaggle) or tell me and I will summarise.

## Methods and fairness
* **Quantization:** bitsandbytes weight-only INT8 (LLM.int8) and NF4. `lm_head` stays FP16 (bitsandbytes default).
* **Sparsity:** structured FFN pruning: each block keeps its top-k hidden units by L1(gate row)+L1(up row)+L1(down column); layers are physically smaller.
* **Recovery:** the same LoRA recipe (`G.LORA`: 500 steps, batch 4 x 512 tokens, rank 16, all linear layers) for every pruned model **and** for a dense control, merged into the weights before quantization. Perplexity without recovery is also logged (`granite3b_noft.csv`).
* **Metrics:** WikiText-2 test perplexity (40 x 1024 tokens); prefill, decode ms/token and tokens/s at batch 1 (128 new tokens) and batch 8 (64 new tokens), 128-token prompt; weight and peak GPU memory; board energy per token (NVML).

## Tested / not tested
* Tested locally on a tiny random Granite: pruning (keeping all units is exactly identity), LoRA recovery + merge, save/reload at a smaller FFN width, the benchmark loop, and the summary notebook on fake data.
* **Not tested:** the real 3B model, bitsandbytes INT8/NF4 and the NVML energy on a T4. First cell to watch: the FP16 sanity check in notebook 1 (the T4 has no bf16; if Granite overflows in FP16 the perplexity is NaN and we need another dtype).
* Expect surprises worth reporting: bitsandbytes INT8 is usually *slower* than FP16 at small batch; NF4 and pruning should be the ones that speed decoding up.
