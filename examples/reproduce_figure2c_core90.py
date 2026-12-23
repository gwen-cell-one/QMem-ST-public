"""Reproduce the CD3E row of manuscript Fig. 2C on CPU."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from qmem_st.data import load_observations, read_config
from qmem_st.metrics import gene_metrics
from qmem_st.predict import load_model, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/figure2c_core90_cd3e.png"))
    args = parser.parse_args()

    examples = Path(__file__).resolve().parent
    config = read_config(examples.parent / "configs" / "ttma1_lung.json")
    observed = load_observations(examples / "ttma1_lung_core90.npz", config)
    gene = config["target_genes"].index("CD3E")
    torch.set_num_threads(1)
    model = load_model(config, "cpu")
    predicted = predict(model, observed, config, fraction=1, seed=9021)["QMem-ST"][:, gene]
    with np.load(examples / "ttma1_lung_core90_truth.npz", allow_pickle=False) as truth:
        measured = truth["labels"][:, gene]
    with np.load(examples / "figure2c_core90_cd3e_baselines.npz", allow_pickle=False) as baseline:
        maps = {"Measured": measured, **{name: baseline[name] for name in baseline.files}}
    maps["QMem-ST"] = predicted

    positions = observed["positions"]
    x, y = np.rint((positions - positions.min(axis=0)) / 32).astype(int).T
    low = min(0, *(values.min() for values in maps.values()))
    high = max(values.max() for values in maps.values())
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#eeeeee")
    fig, axes = plt.subplots(1, len(maps), figsize=(10, 2.05), constrained_layout=True)
    for axis, (name, values) in zip(axes, maps.items()):
        grid = np.full((y.max() + 1, x.max() + 1), np.nan)
        grid[y, x] = values
        image = axis.imshow(grid, cmap=cmap, vmin=low, vmax=high, interpolation="none")
        axis.set_title(name, fontsize=10)
        axis.set(xticks=[], yticks=[])
        axis.set_frame_on(False)
        if name != "Measured":
            score = gene_metrics(values[:, None], measured[:, None]).iloc[0]
            axis.set_xlabel(f"r={score.PCC:.3f}\nMAE={score.MAE:.3f}", fontsize=9)
            print(f"{name}  PCC {score.PCC:.3f}  MAE {score.MAE:.3f}")
    axes[0].set_ylabel("CD3E\ncore 90", fontsize=10)
    legend = fig.colorbar(image, ax=axes.tolist(), shrink=.78, pad=.015, ticks=[0, 1, 2, 3])
    legend.ax.tick_params(labelsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, facecolor="white")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
