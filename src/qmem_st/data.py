"""Observed-only inputs, fixed gene masks and expression preparation."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from scipy.spatial import cKDTree


def read_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding='utf-8'))
    config['_directory'] = str(path.parent)
    return config


def resolve(config, value):
    path = Path(value)
    return path if path.is_absolute() else Path(config['_directory']) / path


def visible_ids(width, fraction, seed):
    if not 0 < float(fraction) <= 1:
        raise ValueError('fraction must be in (0,1]')
    if float(fraction) == 1:
        return np.arange(width)
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    return np.sort(torch.randperm(width, generator=generator)[
        :max(1, round(width*float(fraction)))].numpy())


def transform(counts, method='log1p', scale=1e4):
    counts = np.asarray(counts, dtype=np.float32)
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('Counts must be finite and nonnegative')
    if method == 'log1p':
        return np.log1p(counts)
    if method == 'cpm':
        return np.log1p(counts/np.maximum(counts.sum(1, keepdims=True), 1.)*scale)
    if method == 'identity':
        return counts.copy()
    raise ValueError('Unknown expression transform: '+method)


def observed_arrays(raw, fraction, seed, method='log1p', available=None):
    """Read visible source counts only, before deriving any depth covariate."""
    raw = np.asarray(raw)
    ids = visible_ids(raw.shape[1], fraction, seed)
    active = np.zeros(raw.shape, dtype=bool)
    active[:, ids] = True
    if available is not None:
        active &= np.broadcast_to(np.asarray(available, dtype=bool), raw.shape)
    selected = raw[active].astype(np.float32)
    if not np.isfinite(selected).all() or (selected < 0).any():
        raise ValueError('Visible source counts must be finite and nonnegative')
    measured = np.zeros(raw.shape, dtype=np.float32)
    measured[active] = selected
    depth = np.log1p(measured.sum(1, keepdims=True, dtype=np.float64)).astype(np.float32)
    if method == 'prepared':
        values = measured
    else:
        values = transform(measured, method)
    values[~active] = 0.
    return values, active.astype(np.float32), depth


def neighbours(positions, k=8, method='dense'):
    xy = np.asarray(positions, dtype=np.float32)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError('Coordinates must be a finite N-by-2 array')
    n = len(xy)
    if n < 2:
        return np.zeros((n, 0), dtype=np.int64)
    k = min(int(k), n-1)
    if method == 'dense':
        distance = ((xy[:, None]-xy[None, :])**2).sum(2)
        np.fill_diagonal(distance, np.inf)
        ids = np.argpartition(distance, kth=k-1, axis=1)[:, :k]
        order = np.take_along_axis(distance, ids, 1).argsort(1)
        return np.take_along_axis(ids, order, 1).astype(np.int64)
    if method == 'ckdtree':
        distance, ids = cKDTree(xy).query(xy, k=min(n, max(32, k+1)))
        return np.array([row[np.lexsort((row, dd))][row[np.lexsort((row, dd))] != i][:k]
                         for i, (dd, row) in enumerate(zip(distance, ids))], dtype=np.int64)
    raise ValueError('graph_method must be dense or ckdtree')


def load_observations(path, config):
    """No query target matrix is accepted or opened by this loader."""
    with np.load(path, allow_pickle=False) as z:
        required = [
            'raw_source', 'positions', 'raw_reference_target', 'reference_positions',
            'source_genes', 'target_genes',
        ]
        missing = [key for key in required if key not in z]
        if missing:
            raise ValueError('Missing observation fields: ' + ', '.join(missing))
        values = {key: z[key].copy() for key in required}
        for key in ['reference_source_measured', 'raw_reference_source',
                    'anchor_source', 'anchor_interior']:
            if key in z:
                values[key] = z[key].copy()
    for genes, counts, coordinates in [
        ('source_genes', 'raw_source', 'positions'),
        ('target_genes', 'raw_reference_target', 'reference_positions'),
    ]:
        if values[genes].astype(str).tolist() != config[genes]:
            raise ValueError(genes + ' identities/order differ from the trained model')
        matrix = values[counts]
        if matrix.ndim != 2 or matrix.shape[1] != len(config[genes]) or not len(matrix):
            raise ValueError(counts + ' must contain locations by configured genes')
        if values[coordinates].shape != (len(matrix), 2):
            raise ValueError(coordinates + ' must contain one x/y pair per location')
    return values


def reference_count_scale(observed, fraction, seed):
    """Visible-source-only Xenium/Visium capture-area calibration."""
    ids = visible_ids(observed['raw_source'].shape[1], fraction, seed)
    shared = ids[observed['reference_source_measured'][ids]]
    interior = observed['anchor_interior']
    numerator = observed['anchor_source'][interior][:,shared].sum(dtype=np.float64)
    denominator = observed['raw_reference_source'][interior][:,shared].sum(dtype=np.float64)
    if numerator <= 0 or denominator <= 0:
        raise ValueError('No visible-source calibration support')
    return float(numerator/denominator*32**2/(np.pi*27.5**2))


def bin_counts(counts, coordinates, size=32.):
    """Sum cell counts into occupied square bins in a supplied coordinate frame."""
    counts = np.asarray(counts, dtype=np.float32)
    coordinates = np.asarray(coordinates, dtype=np.float64)
    cells = np.floor(coordinates/float(size)).astype(np.int64)
    occupied, inverse = np.unique(cells, axis=0, return_inverse=True)
    summed = np.zeros((len(occupied), counts.shape[1]), dtype=np.float32)
    np.add.at(summed, inverse, counts)
    return summed, (occupied.astype(np.float32)+.5)*float(size)


def main():
    parser = argparse.ArgumentParser(description='Bin cell-count arrays in a registered coordinate system')
    parser.add_argument('input', help='NPZ with counts, positions and genes')
    parser.add_argument('output')
    parser.add_argument('--bin-size', type=float, default=32.)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as z:
        counts, pos = bin_counts(z['counts'], z['positions'], args.bin_size)
        genes = z['genes'].astype(str)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, counts=counts, positions=pos, genes=genes)


if __name__ == '__main__':
    main()
