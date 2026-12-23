# QMem-ST

Targeted spatial transcriptomics assays measure predefined gene panels, leaving
other genes unobserved at each spot. A paired tissue section can provide
measurements of the missing genes. Using them for imputation requires finding
which reference locations are informative for each query spot.

QMem-ST performs gene imputation in both directions, with each section serving
in turn as the query. A dual-branch variational autoencoder learns relationships
between gene panels and estimates target-gene expression from the observed query
genes. For each query spot, QMem-ST weights candidate reference spots using
learned feature similarity and an optional spatial prior. The resulting attention
weights are shared by the latent and expression readouts. A gene-conditioned
decoder uses the retrieved latent features and measured target-gene expression
to refine the initial prediction.

## Quick start

Run the CD3E example from the first row of [Fig. 2C](paper_data/spatial_panels/Figure2C.png)
using melanoma core 90, the Lung query panel and 100% input. Use Python 3.8 or
later and run the commands from the repository root.

```bash
python -m pip install .
python examples/reproduce_figure2c_core90.py
```

The script runs the frozen QMem-ST Lung model on CPU and uses the four
archived baseline predictions from Fig. 2C. The QMem-ST map should report
**PCC 0.728** and **MAE 0.374** for CD3E. The figure is saved to
`results/figure2c_core90_cd3e.png`.

![CD3E in melanoma core 90, with measured expression and five predictions from Fig. 2C](examples/figure2c_core90_cd3e.png)

## Predict on your own sections

Select the Breast-query or Lung-query configuration according to the
measured panels. Convert your registered query and reference count matrices
to an observation NPZ, then run `qmem-predict` with your configuration
and the `--input` file. Use that same file with `qmem-plot` to draw
target-gene maps. The
[input guide](docs/DATA_FORMAT.md) provides a converter and the required
fields. Different gene panels require training compatible weights.

## Check the paper results

| Goal | Command or input |
| --- | --- |
| Reproduce the CD3E example in Fig. 2C with fresh QMem-ST inference | `python examples/reproduce_figure2c_core90.py` |
| Export manuscript panels [Fig. 2C](paper_data/spatial_panels/Figure2C.png), [Fig. 3C](paper_data/spatial_panels/Figure3C.png) and [Fig. 3D](paper_data/spatial_panels/Figure3D.png), redraw Fig. 6G and verify Tables S10–S11 | `qmem-reproduce --spatial-panels --output results/paper` |
| Run fresh inference in both directions on the tTMA1 test set | Extract the test archive and run `qmem-benchmark --dataset ttma1 --device cpu --output results/ttma1` |
| Run fresh inference on the independent BRCA pair | Supply the prepared pair and run `qmem-benchmark --dataset brca --device cpu --output results/brca` |
| Run regression tests | `python -m unittest discover -s tests -v` |

The three spatial panels are exported as they appear in the paper. Fig. 6G
and the tables are rebuilt from archived scores. Fresh inference checks the
Query and QMem-ST predictions against the manuscript scores. See the
[reproduction guide](reproduce/README.md) and the [data sources](docs/DATA_SOURCES.md)
for preparation and provenance.

## Train a model

With the prepared tTMA1 train and validation files extracted, run:

```bash
qmem-train configs/ttma1_breast.json --manifest datasets/ttma1/breast/manifest.json --device cuda --output results/train_breast
```

Use the Lung config and manifest for the other direction. The trainer
implements the six stages and the five core memory-loss terms described
in the manuscript. The bundled checkpoints are frozen from the benchmark
runs, which included auxiliary optimization terms. The two workflows
share the model and inference code. The [parameters guide](docs/PARAMETERS.md)
gives the training details, and the reproduction guide includes a CPU
smoke test.

## Cite and reuse

Author names and ORCIDs are listed in [CITATION.cff](CITATION.cff).
Please cite the QMem-ST manuscript and the source datasets you use.
The software is [MIT licensed](LICENSE). See the
[third-party notices](THIRD_PARTY_NOTICES.md) for reused components.
