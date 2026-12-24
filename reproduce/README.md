# Reproduce results

Run from the source root after `python -m pip install .`.

1. Run `python -m unittest discover -s tests -v` for checkpoint
   regression, gene-identity validation and invariance to hidden input values.
   Run `python examples/reproduce_figure2c_core90.py` to rerun QMem-ST on
   the CD3E example from the first row of Fig. 2C and plot it alongside
   the measured values and frozen baseline outputs.
2. Run `qmem-reproduce --spatial-panels --output results/paper` to export
   Fig. 2C (tTMA1 spatial expression), Fig. 3C (independent BRCA spatial
   expression) and Fig. 3D (BRCA marker expression on fixed UMAP coordinates).
   The command plots relative changes in PCC, MAE and MSE for Fig. 6G using
   archived readout scores. The generated plot uses its own layout. It also
   recalculates the PCC summaries in Tables S10 and S11 and checks them against
   the reported values. Run without `--spatial-panels` to generate the budget
   plots (Figs. 2E, 3A and 3B) from archived scores in place of the three PNG
   exports.
3. Extract the [test archive](../docs/DATA_SOURCES.md) and run
   `qmem-benchmark --dataset ttma1 --device cpu --output results/ttma1`.
   The script performs fresh inference, aggregates by held-out patient group
   and predefined mask, and checks the scores against the frozen records.
   With the prepared independent BRCA pair, use `--dataset brca` for the
   cross-platform case. To check one budget and mask, add
   `--budgets 0.25 --seeds 9021`.

The archived checkpoints were used for the paper's reported inference.
The minimal trainer uses the core manuscript objective. To verify training
on synthetic input without downloading a large dataset:

```bash
python examples/make_training_demo.py
qmem-train configs/ttma1_breast.json --manifest results/training_demo_data/manifest.json --device cpu --epochs 1 --output results/training_smoke
```

The smoke test exercises the optimization path. It uses synthetic counts
and does not estimate biological performance.
