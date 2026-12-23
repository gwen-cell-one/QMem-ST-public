# Final primary-model parameters

The JSON configurations specify complete gene order and data paths as well as
the following model and inference parameters.

| Parameter | Final value | Purpose |
|---|---|---|
| `panel_dims` | 213/67 or 222/67 | Source and target widths of a direction-specific task |
| `latent_dim` | 128 | Variational and retrieval representation width |
| `translator_hidden_dim` | 128 | Translator encoder/decoder hidden width |
| `hidden_dim` | 192 | Adapter and gene-conditioned decoder width |
| `heads` | 4 | Retrieval attention heads |
| `token_dim` | 64 | Gene-conditioned decoder token width |
| `dropout` | 0.1 | Dropout probability in the fitted architecture |
| `graph_k` | 8 | Within-section spatial neighbours |
| `graph_method` | dense / ckdtree | Original tTMA1 / BRCA neighbour construction |
| `geometry_bandwidth_k` | 16 | Neighbour rank used for the section-wide spatial bandwidth |
| `observation_adapter` | true | Include the explicit gene mask and visible-depth adapter |
| `preserve_full_budget` | false | Use the fitted observation adapter also at full input |
| `depth_stats` | training-fitted | Mean/SD for the visible-source log-depth covariate |
| `query_transform` | log1p | Transform visible query raw counts |
| `reference_transform` | log1p | Transform reference target counts |
| `reference_calibration` | BRCA only | Visible-source capture-area count calibration |

The `source_panel`, `source_genes`, `target_genes` and `checkpoint` fields
identify the trained direction. `example` and `truth` point to separate
prediction and scoring inputs. The frozen external BRCA configuration loads
the Breast-query checkpoint, with no training on BRCA.

`--fraction` retains a proportion of source genes using the original Torch
CPU permutation seeded by `--seed`. Fractions are in (0,1]. All spatial
locations use the same mask. `--chunk` is a positive number of query locations
processed together during retrieval. `--device` selects cpu or cuda.
`--readouts` additionally returns direct reference-transfer predictions, and
`--shuffled` permutes reference expression while retaining coordinates.

## Training

The final stage epochs are 10/60/60/80/80/80 for pretraining, joint translation,
graph adaptation, budget adaptation, observation adaptation and memory.
AdamW uses learning rates 0.001 for the translator and 0.0003 for later stages,
weight decay 1e-5 and gradient clipping at norm 5. Translator minibatches have
128 locations. Validation is evaluated every five epochs using the fixed
validation patients, budgets and mask seeds. The pretraining final epoch is
retained, followed by validation-PCC selection for later stages.

Query stages are frozen before fitting the next adapter. Memory training
freezes the complete query predictor. Its objective includes Smooth-L1
prediction loss, PCC loss (0.1), residual Smooth-L1 and PCC losses (0.1 each),
and correction regularization (0.001). These settings are explicit in
`train.py`. Validation mean gene-wise PCC selects each later-stage checkpoint.

The frozen paper checkpoints come from the earlier benchmark training
recipe, which also used a fallback loss (weight 0.25) and a pair-ranking
loss (weight 0.2, margin 0.002). The release trainer uses the five core
terms above. To compare biological performance of newly trained models,
evaluate them on the held-out data.
