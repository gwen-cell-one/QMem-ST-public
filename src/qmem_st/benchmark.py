"""Re-evaluate QMem-ST and Query on the prepared primary test datasets."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import torch
from .data import read_config,resolve,load_observations
from .predict import load_model,predict
from .metrics import summarize,mask_summary


def read_truth(path):
    with np.load(path,allow_pickle=False) as z:
        return z['labels'].copy() if 'labels' in z else z['log_target'].copy()


def evaluate_ttma(root,device,budgets,seeds):
    rows=[]
    for direction in ['breast','lung']:
        config=read_config(root/'configs'/('ttma1_'+direction+'.json'))
        manifest=resolve(config,config['training_manifest'])
        cases=[r for r in json.loads(manifest.read_text()) if r['split']=='test']
        model=load_model(config,device)
        observed={r['case_id']:load_observations(manifest.parent/r['observations'],config) for r in cases}
        # Truth is opened only by this scoring workflow, never by predict().
        truth={r['case_id']:read_truth(manifest.parent/r['truth']) for r in cases}
        for budget in budgets:
            for seed in (seeds[:1] if budget==1 else seeds):
                predictions={r['case_id']:predict(model,observed[r['case_id']],config,budget,seed) for r in cases}
                for patient in sorted({r['patient'] for r in cases}):
                    ids=[r['case_id'] for r in cases if r['patient']==patient]
                    target=np.concatenate([truth[i] for i in ids])
                    for method in ['QMem-ST','Query']:
                        values=np.concatenate([predictions[i][method] for i in ids])
                        rows.append(dict(dataset='wang',direction=direction,patient=patient,
                            budget=budget,mask_seed=seed,method=method,**summarize(values,target)))
                print('tTMA1',direction,budget,seed,flush=True)
    return rows


def evaluate_brca(root,device,budgets,seeds):
    config=read_config(root/'configs/brca_frozen.json');model=load_model(config,device)
    observed=load_observations(resolve(config,config['example']),config)
    truth=read_truth(resolve(config,config['truth']));rows=[]
    for budget in budgets:
        for seed in (seeds[:1] if budget==1 else seeds):
            values=predict(model,observed,config,budget,seed)
            for method in ['QMem-ST','Query']:
                rows.append(dict(dataset='brca',direction='breast',patient='BRCA1',
                    budget=budget,mask_seed=seed,method=method,**summarize(values[method],truth)))
            print('BRCA',budget,seed,flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='.',help='Release root containing configs, datasets and paper_data')
    parser.add_argument('--dataset',choices=['ttma1','brca','both'],default='both')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--budgets',type=float,nargs='+',default=[1.,.5,.25,.1])
    parser.add_argument('--seeds',type=int,nargs='+',default=[9021,9022,9023,9024,9025])
    parser.add_argument('--output',default='results/benchmark')
    parser.add_argument('--threads',type=int,default=1)
    args=parser.parse_args();torch.set_num_threads(args.threads)
    root=Path(args.root);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    if args.dataset in ['ttma1','both']:rows+=evaluate_ttma(root,args.device,args.budgets,args.seeds)
    if args.dataset in ['brca','both']:rows+=evaluate_brca(root,args.device,args.budgets,args.seeds)
    frame=pd.DataFrame(rows);frame.to_csv(out/'direction_patient_mask_metrics.csv',index=False)
    stats=mask_summary(frame);stats.to_csv(out/'summary.csv',index=False)
    original=pd.read_csv(root/'paper_data/table12_direction_patient_masks.csv')
    original=original[original.method.isin(['Query','Memory'])].copy()
    original['method']=original.method.replace({'Memory':'QMem-ST'})
    keys=['dataset','direction','patient','budget','mask_seed','method']
    matched=frame.merge(original,on=keys,validate='one_to_one',suffixes=('_release','_paper'))
    if len(matched)!=len(frame):raise AssertionError('Benchmark case grid differs from paper records')
    error={m:float(np.abs(matched[m+'_release']-matched[m+'_paper']).max()) for m in ['PCC','MAE','MSE']}
    if any(e>2e-5 for e in error.values()):raise AssertionError('Benchmark differs from frozen paper metrics: '+str(error))
    report=dict(status='passed',case_summaries=len(frame),maximum_metric_difference=error,
        scope='Fresh checkpoint inference for Query and QMem-ST; third-party baseline values are released separately')
    (out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
