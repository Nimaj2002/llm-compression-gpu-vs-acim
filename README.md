# Fewer Bits or Fewer Tiles?

Quantization and structured pruning of LLMs on a GPU (NVIDIA T4) and on an analog in-memory
computing system (the HARP simulator plus a data-converter accuracy simulator).
Models: GPT-2 small, Granite 4.2 3B, SmolLM2-1.7B. Course project for *Hardware for AI*, Sabancı University.

GPU numbers are measured. Converter accuracy and HARP costs are simulated, and costs below
8 bits and the energy of digital outlier channels are estimated. No analog chip was measured.

## Layout

| Folder | Contents |
|---|---|
| `report/report.pdf` | The project report (IEEE format) |
| `experiments/gpt2/` | Converter cost model, accuracy simulator, search, notebooks, results |
| `experiments/granite/` | Granite and SmolLM2 modules, notebooks 01–16, results |
| `experiments/harp/` | Granite patch for HARP, sweeps, notes, results |

## Running

- **Notebooks:** import into Kaggle with a T4 GPU and internet on. See the README in each folder.
- **HARP:** not included here. Clone it, then patch a copy:

```
git clone https://github.com/ibm/harp experiments/harp/repo
git -C experiments/harp/repo checkout 4c46018
cp -r experiments/harp/repo /tmp/harp_gr
python experiments/harp/patch_granite.py /tmp/harp_gr
```

Package versions were not pinned or logged, so results on newer images may differ slightly.
Model checkpoints are not included.

## AI use

AI tools, mainly Claude (Anthropic) through Claude Code, were used extensively, including for
writing the experiment code and notebooks. The author directed the work and is responsible for it.

## License

MIT, see `LICENSE`. HARP, the models and the datasets keep their own licenses.
