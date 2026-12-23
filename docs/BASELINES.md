# Comparison methods in Tables S10 and S11

The release recomputes all Table S10 and S11 summary statistics from the frozen
per-direction/patient/mask records. It reruns Query and QMem-ST prediction from
the supplied final checkpoints. It does not claim to refit all third-party
methods from their original source.

The corresponding method implementations are:

| Method | Original source |
|---|---|
| SpaGE | https://github.com/tabdelaal/SpaGE |
| stPlus | https://github.com/xy-chen16/stPlus |
| SPRITE | https://github.com/sunericd/SPRITE |
| R4ST | DOI: 10.1093/bioinformatics/btag228 |
| SIID | DOI: 10.1101/gr.280555.125 |
| Ridge | scikit-learn Ridge regression |

A dagger denotes fusion with Gaussian spatial transfer from the paired section.
The tTMA1/BRCA tables use equal mixing. References named `Xenium ref.` are
tTMA1 training-core profiles, while `paired Visium` denotes the independent
case's adjacent Visium section. No hidden query target enters prediction or
reference calibration. Exact row identities are preserved in
`paper_data/table12_expected.json`.
