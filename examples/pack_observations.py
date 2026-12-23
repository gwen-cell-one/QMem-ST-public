"""Pack registered query and reference count arrays for a tTMA1-style model."""

import argparse
from pathlib import Path

import numpy as np

from qmem_st.data import read_config


def load_section(path, panel):
    with np.load(path, allow_pickle=False) as section:
        genes = section["genes"].astype(str)
        counts = section["counts"]
        positions = section["positions"]
    if genes.ndim != 1 or len(set(genes)) != len(genes):
        raise ValueError(f"{path}: gene names must be unique and one-dimensional")
    if counts.ndim != 2 or counts.shape[1] != len(genes) or not len(counts):
        raise ValueError(f"{path}: expected nonempty counts with one column per gene")
    if positions.shape != (len(counts), 2) or not np.isfinite(positions).all():
        raise ValueError(f"{path}: expected finite x/y coordinates for each location")
    index = {gene: column for column, gene in enumerate(genes)}
    missing = [gene for gene in panel if gene not in index]
    if missing:
        raise ValueError(f"{path}: missing configured genes: {', '.join(missing)}")
    selected = counts[:, [index[gene] for gene in panel]]
    if not np.isfinite(selected).all() or (selected < 0).any():
        raise ValueError(f"{path}: selected counts must be finite and nonnegative")
    return selected, positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("query")
    parser.add_argument("reference")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = read_config(args.config)
    if config["dataset"].lower() == "brca":
        parser.error("BRCA additionally requires the calibration arrays in docs/DATA_FORMAT.md")
    source = config["source_genes"]
    target = config["target_genes"]
    source_counts, query_xy = load_section(args.query, source)
    target_counts, reference_xy = load_section(args.reference, target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, raw_source=source_counts, positions=query_xy,
        raw_reference_target=target_counts, reference_positions=reference_xy,
        source_genes=np.asarray(source, dtype=str), target_genes=np.asarray(target, dtype=str),
    )


if __name__ == "__main__":
    main()
