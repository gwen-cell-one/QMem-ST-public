"""Export manuscript maps and rebuild comparisons from frozen scores."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import mask_summary

BUDGETS = (1.0, 0.5, 0.25, 0.1)
SPATIAL_PANELS = ("Figure2C", "Figure3C", "Figure3D")
METRICS = ["PCC", "MAE", "MSE"]
TTMA1 = ["QMem-ST", "Ridge", "SPRITE", "SpaGE", "R4ST", "stPlus", "Gaussian"]
BRCA = {
    "Memory": "QMem-ST", "SIID": "SIID", "SpaGE_paired": "SpaGE",
    "stPlus_Wang": "stPlus", "SPRITE": "SPRITE", "R4ST": "R4ST",
}
METHOD_COLORS = {
    "QMem-ST": "#c76b59", "SIID": "#b9a071", "SpaGE": "#afa0b5",
    "stPlus": "#9992b4", "SPRITE": "#7d9ab8", "R4ST": "#90a2aa",
    "Ridge": "#92aa90", "Gaussian": "#bbbbbb",
}
BRCA_REFERENCES = {
    "SpaGE_Wang": "SpaGE (Xenium ref.)", "stPlus_Wang": "stPlus (Xenium ref.)",
    "SpaGE_paired": "SpaGE (paired Visium)", "SPRITE": "SPRITE (paired Visium)",
    "R4ST": "R4ST (paired Visium)", "SIID": "SIID (paired, adapted)",
}


def display_method(method, dataset):
    base, _, suffix = method.partition("+")
    display = "QMem-ST" if base == "Memory" else base
    if dataset == "brca":
        display = BRCA_REFERENCES.get(base, display)
    return display + ("+" + suffix if suffix else "")


def verify_tables(summary, data, output):
    expected = json.loads((data / "table12_expected.json").read_text(encoding="utf-8"))
    for key, dataset, number in [("1", "wang", 10), ("2", "brca", 11)]:
        table = summary.loc[summary.dataset.eq(dataset)].copy()
        table["method"] = table["method"].apply(display_method, args=(dataset,))
        table = table.set_index(["method", "budget"], verify_integrity=True)
        rows = []
        for row in expected[key]["rows"]:
            method = row["method"]
            for budget, published in zip(BUDGETS, row["cells"]):
                score = table.loc[(method, budget)]
                sd = None if pd.isna(score.PCC_SD) else round(float(score.PCC_SD), 4)
                if round(float(score.PCC), 4) != published["mean"] or sd != published["sd"]:
                    raise ValueError(f"Table S{number} mismatch for {method}, budget {budget}")
                rows.append({
                    "method": method.replace("+G", "†"), "budget": budget, "PCC": score.PCC,
                    "PCC_mask_SD": score.PCC_SD, "n_masks": int(score.n_masks),
                })
        pd.DataFrame(rows).to_csv(output / f"TableS{number}.csv", index=False)


def panel_scores(summary, dataset, methods, budgets, metric, output, name):
    scores = summary.loc[summary.dataset.eq(dataset)].set_index(["method", "budget"])
    order = pd.MultiIndex.from_product([list(methods), budgets], names=["method", "budget"])
    scores = scores.loc[order, [metric, metric + "_SD", "n_masks"]].reset_index()
    scores["method"] = scores["method"].map(methods)
    scores.to_csv(output / (name + ".csv"), index=False)
    return scores


def endpoint_bars(scores, metric, horizontal):
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.4), sharey=True, constrained_layout=True)
    for ax, (budget, group) in zip(axes, scores.groupby("budget", sort=False)):
        labels = group.method
        values = group[metric]
        errors = group[metric + "_SD"].fillna(0) if budget < 1 else None
        colors = [METHOD_COLORS[name] for name in labels]
        if horizontal:
            ax.barh(labels, values, xerr=errors, color=colors, capsize=2)
            ax.set_xlabel(metric)
        else:
            ax.bar(labels, values, yerr=errors, color=colors, capsize=2)
            ax.tick_params(axis="x", rotation=45)
        ax.set_title(f"{budget:.0%} input")
        ax.spines[["top", "right"]].set_visible(False)
    if horizontal:
        axes[0].invert_yaxis()
    else:
        axes[0].set_ylabel(metric)
    return fig


def pcc_curve(scores):
    fig, ax = plt.subplots(figsize=(4.1, 2.7), constrained_layout=True)
    for method, group in scores.groupby("method", sort=False):
        ax.errorbar(range(len(group)), group.PCC, group.PCC_SD.fillna(0),
                    marker="o", markersize=3, capsize=2,
                    color=METHOD_COLORS[method], label=method)
    ax.set_xticks(range(len(BUDGETS)), [f"{budget:.0%}" for budget in BUDGETS])
    ax.set(xlabel="Visible query genes", ylabel="Mean gene-wise PCC")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    return fig


def readout_gains(data, output):
    scores = pd.read_csv(data / "figure6g_case_scores.csv")
    rows = []
    for case, group in scores.groupby("case", sort=False):
        group = group.set_index("method", verify_integrity=True)
        for baseline in ["Expression only", "Latent only"]:
            gain = 100 * (group.loc["Dual readout", METRICS] / group.loc[baseline, METRICS] - 1)
            gain[["MAE", "MSE"]] *= -1
            rows.append({"case": case, "baseline": baseline, **gain.to_dict()})
    gains = pd.DataFrame(rows)
    gains.to_csv(output / "Figure6G.csv", index=False)
    scores.to_csv(output / "Figure6G_scores.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.19, right=.98, top=.74, bottom=.22, wspace=.12)
    for ax, (case, group) in zip(axes, gains.groupby("case", sort=False)):
        positions = np.arange(len(group))
        for metric, color, shift in zip(METRICS, ["#3e7296", "#ad673e", "#538372"], [-.18, 0, .18]):
            ax.scatter(group[metric], positions + shift, c=color, label=metric, s=20)
            for value, level in zip(group[metric], positions + shift):
                ax.annotate(f"{value:.1f}", (value, level), xytext=(0, 4),
                            textcoords="offset points", ha="center", fontsize=7)
        ax.axhline(.5, color=".75", linewidth=.75)
        ax.set_yticks(positions, group.baseline)
        ax.set(xlim=(0, 47), xlabel="Relative improvement (%)", title=case)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", frameon=False, fontsize=8, ncol=3)
    return fig


def save(fig, output, name, formats):
    for extension in formats:
        fig.savefig(output / f"{name}.{extension}", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("paper_data"))
    parser.add_argument("--output", type=Path, default=Path("results/paper"))
    parser.add_argument("--formats", default="svg,png", help="Formats for redrawn plots: svg,png,pdf")
    parser.add_argument(
        "--spatial-panels", action="store_true",
        help="Export manuscript panels 2C, 3C and 3D as PNGs in place of the budget plots",
    )
    args = parser.parse_args()
    formats = args.formats.split(",")
    if any(fmt not in {"svg", "png", "pdf"} for fmt in formats):
        parser.error("Supported figure formats are svg, png and pdf")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = mask_summary(pd.read_csv(args.data / "table12_direction_patient_masks.csv"))
    verify_tables(summary, args.data, args.output)
    if args.spatial_panels:
        for panel in SPATIAL_PANELS:
            source = args.data / "spatial_panels" / f"{panel}.png"
            destination = args.output / source.name
            if source.resolve() != destination.resolve():
                copyfile(source, destination)
            print(destination)
    else:
        ttma1 = {("Memory" if method == "QMem-ST" else method): method for method in TTMA1}
        figure2e = panel_scores(summary, "wang", ttma1, (1.0, 0.1), "PCC", args.output, "Figure2E")
        figure3a = panel_scores(summary, "brca", BRCA, BUDGETS, "PCC", args.output, "Figure3A")
        figure3b = panel_scores(summary, "brca", BRCA, (1.0, 0.1), "MAE", args.output, "Figure3B")
        save(endpoint_bars(figure2e, "PCC", False), args.output, "Figure2E", formats)
        save(pcc_curve(figure3a), args.output, "Figure3A", formats)
        save(endpoint_bars(figure3b, "MAE", True), args.output, "Figure3B", formats)
        for panel in ("Figure2E", "Figure3A", "Figure3B"):
            print(args.output / f"{panel}.csv")
    save(readout_gains(args.data, args.output), args.output, "Figure6G", formats)
    for name in ("Figure6G", "TableS10", "TableS11"):
        print(args.output / f"{name}.csv")


if __name__ == "__main__":
    main()
