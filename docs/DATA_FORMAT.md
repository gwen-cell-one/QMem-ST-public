# Prepared data

Prediction inputs use NumPy NPZ files loaded with `allow_pickle=False`.
Rows are query or reference spatial locations and columns follow the explicit
gene lists in the corresponding configuration.

| Field | Shape | Meaning |
|---|---|---|
| `raw_source` | N x G | Observed query source-gene counts before artificial masking |
| `positions` | N x 2 | Query coordinates in the common spatial frame |
| `raw_reference_target` | R x T | Measured reference target-gene counts |
| `reference_positions` | R x 2 | Reference coordinates in the same frame |
| `source_genes` | G | Source-gene names, in the trained order |
| `target_genes` | T | Target-gene names, in the trained order |

The source and target gene sets are disjoint in the primary tTMA1 task.
The model predicts T target genes for all N query locations. Hidden source
entries may be unavailable: only the explicitly visible subset contributes
to query values, binary observation masks and visible-count depth.

Truth files are separate. They contain `labels` (tTMA1) or `log_target`
(BRCA), an N x T matrix on the scoring scale. The prediction API accepts
neither a truth path nor a target-expression argument.

For BRCA, additional observed-only fields are `raw_reference_source`,
`reference_source_measured`, `anchor_source` and `anchor_interior`. These are
used to calibrate reference counts from genes visible in both assays, before
log transformation. The scale is recomputed for every input mask.

## Preparing counts

```bash
qmem-prepare cell_arrays.npz occupied_bins.npz --bin-size 32
```

The input contains `counts`, `positions` and `genes`. The command sums counts
within occupied square bins. Coordinates must first be put into the desired
registered frame. The released manuscript data already contain the fixed
coordinate-density alignment (tTMA1) or published image registration (BRCA).
The code does not estimate a new registration during prediction.

### Pack two sections for prediction

Save each registered section as an NPZ with `counts` (locations by genes),
`positions` (x/y) and `genes` (unique gene symbols in count-column order).
Counts are raw nonnegative values. If you begin with single-cell Xenium
coordinates, run the binning command above first when working at the paper's
32 µm resolution.

```bash
python examples/pack_observations.py configs/ttma1_breast.json query.npz reference.npz my_pair.npz
qmem-predict configs/ttma1_breast.json --input my_pair.npz --device cpu --output results/my_pair.npz
```

The converter uses the names in the configuration to put count columns in
the trained order. Every configured source gene must be measured in the
query and every configured target gene in the reference. Extra genes can
remain in either input. This workflow uses the entire supplied source
panel. The `--fraction` and `--seed` options simulate a study mask on a
measured source panel. A different panel requires a matching configuration
and weights. BRCA-style inputs also require the calibration arrays above.

## Training manifest

The manifest is a JSON array with one record per case:

```json
{
  "case_id": "104",
  "patient": "tTMA1:BrC:4",
  "split": "test",
  "observations": "observations/core_104.npz",
  "truth": "truth/core_104.npz"
}
```

Paths are relative to the manifest. Patient groups are checked for overlap.
Training never opens `test` records. In each acquisition-direction task, panel
A denotes the unique source genes (213 for Breast or 222 for Lung) and panel B
the 67 shared target genes. The variational translator learns reciprocal
relationships during training, while the evaluated query uses panel A.
