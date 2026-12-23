# Manuscript source records

| File | Scope |
| --- | --- |
| `table12_direction_patient_masks.csv` | Matched-mask directional patient scores used in Tables S10–S11 and the numerical panels of Figs. 2E and 3A–B. The historic `table12` task identifier is retained in the CSV. |
| `table12_expected.json` | Published PCC means and sample SDs to four decimals. Keys `1` and `2` refer to Tables S10 and S11, respectively. |
| `figure6g_case_scores.csv` | Full-precision results for P2 from the held-out ST fold, P4 from paired Visium sections and CRIG14 from paired core and edge Visium sections. |
| `figure2D_moments.csv` | Per-gene expression mean and variance for the ovarian core 149 example, used for a regression test. |
| `spatial_panels/Figure2C.png` | tTMA1 spatial marker expression as displayed in Fig. 2C. |
| `spatial_panels/Figure3C.png` | Independent BRCA spatial marker expression as displayed in Fig. 3C. |
| `spatial_panels/Figure3D.png` | Independent BRCA marker expression on the fixed UMAP coordinates in Fig. 3D. |

The spatial PNGs are extracted from the reviewed Fig. 2 and Fig. 3 artwork,
including the original scores and color scales. The data guide identifies
the underlying tTMA1 and Janesick datasets.

The matching source masks use seed 9021 at full input and seeds 9021–9025
at each reduced budget. Means across direction and patient precede the
calculation of means and sample SDs across masks. The readout panel uses
the relative PCC gain and relative error reductions with respect to each
single readout.
