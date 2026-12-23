"""Gene-wise expression scores and the paper's patient/mask aggregation."""
import numpy as np
import pandas as pd


def gene_metrics(prediction, truth):
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if prediction.shape != truth.shape or not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError('Prediction and truth must be finite matrices of equal shape')
    x = prediction-prediction.mean(0)
    y = truth-truth.mean(0)
    valid = (y*y).sum(0) > 1e-12
    pcc = (x*y).sum(0)/np.maximum(np.sqrt((x*x).sum(0)*(y*y).sum(0)), 1e-12)
    return pd.DataFrame(dict(PCC=pcc, valid=valid,
        MAE=np.abs(prediction-truth).mean(0), MSE=((prediction-truth)**2).mean(0)))


def summarize(prediction, truth):
    genes = gene_metrics(prediction, truth)
    if not genes.valid.any():
        raise ValueError('No varying target genes to score')
    return dict(PCC=float(genes.loc[genes.valid, 'PCC'].mean()),
                MAE=float(genes.MAE.mean()), MSE=float(genes.MSE.mean()))


def mask_summary(frame, metrics=('PCC','MAE','MSE')):
    """Average directions/groups within each mask before calculating mask SD."""
    keys = [c for c in ['dataset','method','budget'] if c in frame]
    mask_means = frame.groupby(keys+['mask_seed'], sort=False)[list(metrics)].mean().reset_index()
    rows = []
    for key, group in mask_means.groupby(keys, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(keys, key))
        for metric in metrics:
            row[metric] = float(group[metric].mean())
            row[metric+'_SD'] = float(group[metric].std(ddof=1)) if len(group) > 1 else None
        row['n_masks'] = len(group)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    import argparse,json
    from pathlib import Path
    parser=argparse.ArgumentParser(description='Score saved predictions against a separate truth NPZ')
    parser.add_argument('predictions')
    parser.add_argument('truth')
    parser.add_argument('--method',default='QMem-ST')
    parser.add_argument('--output',help='Optional JSON output path')
    args=parser.parse_args()
    with np.load(args.predictions,allow_pickle=False) as z:prediction=z[args.method].copy()
    with np.load(args.truth,allow_pickle=False) as z:truth=z['labels'].copy() if 'labels' in z else z['log_target'].copy()
    report=summarize(prediction,truth)
    text=json.dumps({'method':args.method,**report},indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        Path(args.output).write_text(text+'\n',encoding='utf-8')
    print(text)


if __name__=='__main__':main()
