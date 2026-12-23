"""Main-text expression-distribution and gene-correlation calculations."""
import numpy as np
from scipy.cluster.hierarchy import linkage,leaves_list


def expression_moments(values, measured):
    """Mean and population variance, scaled by the measured totals."""
    values=np.asarray(values,dtype=np.float64)
    measured=np.asarray(measured,dtype=np.float64)
    if values.shape!=measured.shape or values.ndim!=2:
        raise ValueError('Expected matching spot-by-gene matrices')
    mean=measured.mean(0);variance=measured.var(0,ddof=0)
    if mean.sum()<=0 or variance.sum()<=0:
        raise ValueError('Measured mean/variance totals must be positive')
    return {'order':np.argsort(mean,kind='stable'),
            'mean':values.mean(0)/mean.sum(),
            'variance':values.var(0,ddof=0)/variance.sum()}


def gene_correlation_recovery(values,measured,subset='HVG50',n_genes=50):
    """Measured-defined genes/order and upper-triangle matrix PCC."""
    values=np.asarray(values,dtype=np.float64)
    measured=np.asarray(measured,dtype=np.float64)
    if values.shape!=measured.shape or measured.shape[1]<n_genes:
        raise ValueError('Expected matching matrices with enough target genes')
    if subset not in ['HEG50','HVG50']:
        raise ValueError('subset must be HEG50 or HVG50')
    statistic=measured.mean(0) if subset=='HEG50' else measured.var(0,ddof=0)
    ids=np.argsort(-statistic,kind='stable')[:n_genes]
    target=np.nan_to_num(np.corrcoef(measured[:,ids],rowvar=False))
    prediction=np.nan_to_num(np.corrcoef(values[:,ids],rowvar=False))
    order=leaves_list(linkage(target,method='ward'))
    ii=np.triu_indices(n_genes,1)
    pcc=float(np.corrcoef(prediction[ii],target[ii])[0,1])
    return {'gene_indices':ids[order], 'measured':target[order][:,order],
            'predicted':prediction[order][:,order], 'matrix_PCC':pcc}
