"""Draw target-gene expression on the query section from saved predictions."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import read_config, resolve
from .metrics import gene_metrics


def load_maps(config, observations, predictions, truth, genes):
    targets = config["target_genes"]
    missing = [gene for gene in genes if gene not in targets]
    if missing:
        raise ValueError("Genes absent from the target panel: " + ", ".join(missing))
    with np.load(observations, allow_pickle=False) as inputs:
        positions = inputs["positions"]
        if inputs["target_genes"].astype(str).tolist() != targets:
            raise ValueError("Observation target gene order differs from the configuration")
    if positions.ndim != 2 or positions.shape[1] != 2 or not len(positions):
        raise ValueError("Expected nonempty query coordinates with x and y columns")
    if not np.isfinite(positions).all():
        raise ValueError("Query coordinates must be finite")
    maps = {}
    if truth is not None:
        with np.load(truth, allow_pickle=False) as archive:
            maps["Measured"] = archive["labels"] if "labels" in archive else archive["log_target"]
    with np.load(predictions, allow_pickle=False) as archive:
        for method in ("Query", "QMem-ST"):
            maps[method] = archive[method]
    columns = [targets.index(gene) for gene in genes]
    for method, expression in maps.items():
        if expression.shape != (len(positions), len(targets)):
            raise ValueError(f"{method} does not match the query positions and target panel")
        selected = expression[:, columns]
        if not np.isfinite(selected).all():
            raise ValueError(f"{method} expression must be finite")
        maps[method] = selected
    return positions, maps


def draw_maps(positions, maps, genes, output):
    fig, axes = plt.subplots(
        len(genes), len(maps), squeeze=False, constrained_layout=True,
        figsize=(2.1 * len(maps) + .45, 1.55 * len(genes) + .45),
    )
    correlations = {}
    if "Measured" in maps:
        correlations = {
            method: gene_metrics(values, maps["Measured"])
            for method, values in maps.items() if method != "Measured"
        }
    point_size = np.clip(7500 / len(positions), 1, 18)
    for row, gene in enumerate(genes):
        stacked = np.column_stack([values[:, row] for values in maps.values()])
        low = min(0.0, stacked.min())
        high = max(low + 1e-6, stacked.max())
        for col, (method, values) in enumerate(maps.items()):
            axis = axes[row, col]
            points = axis.scatter(
                positions[:, 0], positions[:, 1], c=values[:, row],
                vmin=low, vmax=high, cmap="viridis", marker="s",
                s=point_size, linewidths=0, rasterized=len(positions) > 5000,
            )
            axis.set_aspect("equal")
            axis.invert_yaxis()
            axis.set(xticks=[], yticks=[])
            axis.set_frame_on(False)
            if row == 0:
                axis.set_title(method, fontsize=10)
            if col == 0:
                axis.set_ylabel(gene, rotation=0, labelpad=18, va="center")
            if method in correlations and correlations[method].loc[row, "valid"]:
                score = correlations[method].loc[row, "PCC"]
                axis.set_xlabel(f"PCC {score:.2f}", fontsize=8, labelpad=0)
        bar = fig.colorbar(points, ax=axes[row].tolist(), shrink=.7, pad=.02)
        bar.ax.tick_params(labelsize=7)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--input", type=Path, help="Observation NPZ used for prediction")
    parser.add_argument("--truth", type=Path, help="Optional measured query expression")
    parser.add_argument("--genes", required=True, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = read_config(args.config)
    if args.input is None and "example" not in config:
        parser.error("--input is required when no example is configured")
    observations = args.input or resolve(config, config["example"])
    try:
        positions, maps = load_maps(config, observations, args.predictions, args.truth, args.genes)
    except (KeyError, ValueError) as error:
        parser.error(str(error))
    draw_maps(positions, maps, args.genes, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
