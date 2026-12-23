# Data sources and archive layout

## Test inputs

- `examples/` contains the Lung-query observations and separate scoring
  truth for tTMA1 melanoma core 90. The CD3E baseline arrays contain the
  four predictions plotted in the first row of Fig. 2C.
  The directory also contains inputs and expected values for regression tests. These
  are extracts from the processed spatial transcriptomics data deposited by
  Huan Wang, [Zenodo v2](https://doi.org/10.5281/zenodo.16848917),
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  QMem-ST preparation selects genes, bins counts into occupied 32 µm cells
  of the spatial grid, and records the matched coordinate frame.
- `QMem-ST-ttma1-test-v0.2.0.zip` contains all 25 held-out core pairs
  in each of the Breast and Lung query directions, their scoring truth,
  the case manifests and the expected patient-level results. Extract the
  ZIP next to `configs/` so that `datasets/ttma1/` is under the code root.
  The archive records the upstream attribution and carries CC BY 4.0.
- `QMem-ST-ttma1-train-validation-v0.2.0.zip` contains the 74 training and
  35 validation core pairs in each direction and uses the same layout.
  It is needed for training on actual tTMA1 data.
- The independent BRCA test pair uses *In Situ Sample 1, Replicate 1* and
  the paired *Visium Spatial* data from
  [Janesick et al.](https://doi.org/10.1038/s41467-023-43458-x).
  The [10x data page](https://www.10xgenomics.com/products/xenium-in-situ/preview-dataset-human-breast)
  and [registration companion](https://github.com/10XGenomics/janesick_nature_comms_2023_companion)
  describe the original downloads and registration. With prepared inputs,
  the BRCA config expects `datasets/brca/observations.npz` and scoring
  truth in `datasets/brca/truth.npz`. The frozen BRCA scores and plots
  can be reproduced from the included numerical records.

The data archives are separate from the software ZIP. The MIT license
covers software. Data have their own source terms.

## Numerical records

The [paper-data notes](../paper_data/README.md) identify the frozen sources
and aggregation for each released panel and table. The exploratory cSCC
case summaries use GSE144239 and
[E-MTAB-17814](https://doi.org/10.6019/E-MTAB-17814).
