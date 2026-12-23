"""Six-stage training on prepared query/reference cases.

The numerical losses and frozen-stage schedule follow the final tTMA1 fits.
Prediction uses a separate observed-only interface in qmem_st.predict.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from .data import visible_ids, neighbours as _knn_neighbours, read_config, resolve
from .model import (VariationalTranslator, QuerySpatialGraph, QueryBudgetAdapter,
                    QueryObservationAdapter, QMemST, kl_loss)

BUDGETS=(1.,.5,.25,.1)
PROBS=(.35,.25,.2,.2)
MASK_SEEDS=(9021,9022,9023)
SEED=2021
VALIDATE_EVERY=5
EPOCHS=dict(pretrain=10,joint=60,graph=60,output_adapter=80,mask_depth=80,memory=80)
DEVICE=torch.device('cpu')
ARCH=dict(latent_dim=128,translator_hidden_dim=128,hidden_dim=192,token_dim=64,heads=4,dropout=.1,mask_dim=32,geometry_bandwidth_k=16)
TRANSLATOR_LR=.001
LATER_LR=.0003
WEIGHT_DECAY=1e-5
CLIP_NORM=5.
BATCH_SIZE=128

def visible_arrays(raw, ids):
    selected=np.asarray(raw[:,ids],dtype=np.float32)
    if not np.isfinite(selected).all() or (selected<0).any():
        raise ValueError('Invalid observed counts')
    values=np.zeros(raw.shape,np.float32); values[:,ids]=np.log1p(selected)
    mask=np.zeros(raw.shape,np.float32); mask[:,ids]=1.
    depth=np.log1p(selected.sum(1,keepdims=True,dtype=np.float64)).astype(np.float32)
    return values,mask,depth

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def seed_all():
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)


@dataclass
class Observed:
    raw_source:np.ndarray
    positions:np.ndarray
    raw_reference_target:np.ndarray
    reference_positions:np.ndarray


@dataclass
class Case:
    core:str
    patient:str
    split:str
    observed:Observed


def fit_depth(cases):
    if not cases or any(c.split!='train' for c in cases):raise PermissionError('Depth fit accepts TRAIN only')
    blocks=[]
    for c in cases:
        for budget in BUDGETS:
            for seed in MASK_SEEDS:
                ids=visible_ids(c.observed.raw_source.shape[1],budget,seed)
                blocks.append(visible_arrays(c.observed.raw_source,ids)[2].ravel())
    values=np.concatenate(blocks).astype(np.float64)
    return dict(mean=float(values.mean()),std=max(float(values.std()),1e-6),fit_patients=sorted({c.patient for c in cases}),
                fit_split='train',n_observations=len(values))


def correlation_loss(a,b):
    return 1-F.cosine_similarity(a-a.mean(0),b-b.mean(0),dim=0,eps=1e-8).mean()


def gene_metrics(pred,truth):
    pred=np.asarray(pred,dtype=np.float64);truth=np.asarray(truth,dtype=np.float64)
    if pred.shape!=truth.shape or not np.isfinite(pred).all() or not np.isfinite(truth).all():raise ValueError('Invalid scoring matrices')
    a=pred-pred.mean(0);b=truth-truth.mean(0)
    valid=(b*b).sum(0)>1e-12
    corr=(a*b).sum(0)/np.maximum(np.sqrt((a*a).sum(0)*(b*b).sum(0)),1e-12)
    return corr,valid,np.abs(pred-truth).mean(0),((pred-truth)**2).mean(0)


def score(cases,labels,predictions):
    rows=[]
    for patient in sorted({c.patient for c in cases}):
        ids=[i for i,c in enumerate(cases) if c.patient==patient]
        y=np.concatenate([labels[cases[i].core] for i in ids]);p=np.concatenate([predictions[i] for i in ids])
        corr,valid,mae,mse=gene_metrics(p,y)
        if not valid.any():raise ValueError('Patient has no varying measured targets')
        rows.append(dict(patient=patient,PCC=float(corr[valid].mean()),MAE=float(mae.mean()),MSE=float(mse.mean()),
            valid_targets=int(valid.sum()),n_bins=len(y)))
    return rows,float(np.mean([r['PCC'] for r in rows]))


class Runtime:
    """Observed-only neural inference. Labels are never an attribute."""
    def __init__(self,cases,stats):
        self.stats=stats;self.data={};self.cache={}
        for c in cases:
            o=c.observed
            self.data[c.core]=dict(raw=o.raw_source,
                nn=torch.tensor(_knn_neighbours(o.positions,8),device=DEVICE),
                rnn=torch.tensor(_knn_neighbours(o.reference_positions,8),device=DEVICE),
                pos=torch.tensor(o.positions,device=DEVICE),rpos=torch.tensor(o.reference_positions,device=DEVICE),
                ref=torch.tensor(np.log1p(o.raw_reference_target),device=DEVICE))

    def inputs(self,c,budget,seed,cached=False):
        key=(c.core,float(budget),int(seed))
        if cached and key in self.cache:return self.cache[key]
        d=self.data[c.core];ids=visible_ids(d['raw'].shape[1],budget,seed)
        value,mask,depth=visible_arrays(d['raw'],ids)
        depth=(depth-self.stats['mean'])/self.stats['std']
        ans=tuple(torch.tensor(x,device=DEVICE) for x in (value,mask,depth))
        if cached:self.cache[key]=ans
        return ans

    def query(self,model,c,budget,seed,kind,cached=False,return_details=False):
        x,mask,depth=self.inputs(c,budget,seed,cached);d=self.data[c.core]
        if kind=='translator':return model.translate_with_state(x,'A')[1]
        if kind=='graph':result=model.spatial_state(x,'A',d['nn'],budget)
        elif kind=='output_adapter':result=model.spatial_state(x,'A',d['nn'],budget)
        else:
            model.set_observation_context('A',mask,depth)
            try:result=model.spatial_state(x,'A',d['nn'],budget)
            finally:model.clear_observation_context()
        return result if return_details else result[1]

    def memory(self,model,c,budget,seed,cached=False):
        x,mask,depth=self.inputs(c,budget,seed,cached);d=self.data[c.core];ref=d['ref']
        return model(query_expression=x,source_panel='A',query_neighbours=d['nn'],
            reference_expression=ref,reference_neighbours=d['rnn'],query_positions=d['pos'],reference_positions=d['rpos'],
            query_mask=mask,query_log_depth=depth,query_gene_fraction=budget)


def conditions(budgets=BUDGETS):
    for budget in budgets:
        for seed in ((MASK_SEEDS[0],) if budget==1. else MASK_SEEDS):yield budget,seed


@torch.no_grad()
def evaluate(model,cases,labels,runtime,kind,all_budgets=True):
    model.eval();values=[]
    for budget in (BUDGETS if all_budgets else (1.,)):
        mask_scores=[]
        for _,seed in conditions((budget,)):
            pred=[(runtime.memory(model,c,budget,seed,cached=True)[0] if kind=='memory'
                   else runtime.query(model,c,budget,seed,kind,cached=True)).cpu().numpy() for c in cases]
            mask_scores.append(score(cases,labels,pred)[1])
        values.append(np.mean(mask_scores))
    return float(np.mean(values))


def state_cpu(model):return copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})


def save_stage(folder,stage,model,history,best_epoch,best_score):
    torch.save(state_cpu(model),folder/(stage+'.pt'))
    pd.DataFrame(history).to_csv(folder/(stage+'_history.csv'),index=False)
    write(folder/(stage+'_report.json'),dict(status='complete',best_epoch=best_epoch,validation_PCC=best_score,
        test_expression_access=False,checkpoint_sha256=sha(folder/(stage+'.pt'))))


def restore_stage(folder,stage,model):
    report=folder/(stage+'_report.json');path=folder/(stage+'.pt')
    if not report.exists():return False
    r=read(report)
    if r['status']!='complete' or r['checkpoint_sha256']!=sha(path):raise ValueError('Checkpoint verification failed')
    model.load_state_dict(torch.load(path,map_location=DEVICE));model.eval();return True


def train_translator(folder,cases,labels,runtime,dims):
    model=VariationalTranslator(dims['A'],dims['B'],ARCH['translator_hidden_dim'],ARCH['latent_dim'],ARCH['dropout']).to(DEVICE)
    xt=torch.tensor(np.concatenate([np.log1p(c.observed.raw_source) for c in cases['train']]),device=DEVICE)
    yt=torch.tensor(np.concatenate([labels[c.core] for c in cases['train']]),device=DEVICE)
    for stage in ('pretrain','joint'):
        seed_all()
        if restore_stage(folder,stage,model):continue
        params=(list(model.rna_encoder.parameters())+list(model.met_encoder.parameters())+
                list(model.rna_decoder.parameters())+list(model.met_decoder.parameters())+
                (list(model.rna_pretranslator.parameters())+list(model.met_pretranslator.parameters()) if stage=='pretrain' else list(model.translator.parameters())))
        opt=torch.optim.AdamW(params,lr=TRANSLATOR_LR,weight_decay=WEIGHT_DECAY)
        best=-np.inf;best_state=None;best_epoch=None;history=[]
        for epoch in range(1,EPOCHS[stage]+1):
            model.train();losses=[]
            for ids in torch.randperm(len(xt),device=DEVICE).split(BATCH_SIZE):
                x,y=xt[ids],yt[ids]
                if stage=='pretrain':
                    z=model.pretrain_forward(x,y,True)
                    loss=F.mse_loss(z['rna_recon'],x)+F.mse_loss(z['met_recon'],y)
                else:
                    z=model.joint_forward(x,y,True)
                    loss=sum(F.mse_loss(z[k],v) for k,v in [('r2r',x),('m2r',x),('r2m',y),('m2m',y)])
                    loss=loss+.1*(correlation_loss(z['r2m'],y)+correlation_loss(z['m2r'],x))/2
                loss=loss+.0001*(kl_loss(z['rna_mu'],z['rna_logvar'])+kl_loss(z['met_mu'],z['met_logvar']))
                if not torch.isfinite(loss):raise ValueError('Nonfinite translator objective')
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,CLIP_NORM);opt.step();losses.append(loss.item())
            row=dict(epoch=epoch,train_loss=float(np.mean(losses)))
            if stage=='joint' and (epoch%VALIDATE_EVERY==0 or epoch==EPOCHS[stage]):
                metric=evaluate(model,cases['validation'],labels,runtime,'translator',False)
                row['validation_PCC']=metric
                if metric>best:best=metric;best_state=state_cpu(model);best_epoch=epoch
            if epoch%10==0:
                print(folder.name,stage,epoch,row,flush=True);write(folder/'progress.json',dict(stage=stage,**row))
            history.append(row)
        if stage=='pretrain':best_epoch=EPOCHS[stage];best=None
        else:model.load_state_dict(best_state)
        save_stage(folder,stage,model,history,best_epoch,best)
    return model.eval()


def train_stage(folder,stage,model,cases,labels,runtime):
    seed_all();model.zero_grad(set_to_none=True)
    if restore_stage(folder,stage,model):return model
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=LATER_LR,weight_decay=WEIGHT_DECAY)
    rng=np.random.default_rng(SEED);best=-np.inf;best_state=None;best_epoch=None;history=[]
    frozen_before={k:v.detach().cpu().clone() for k,v in model.named_parameters() if not v.requires_grad}
    for epoch in range(1,EPOCHS[stage]+1):
        model.train();losses=[]
        for index in rng.permutation(len(cases['train'])):
            c=cases['train'][index];y=torch.tensor(labels[c.core],device=DEVICE)
            budget=1. if stage=='graph' else float(rng.choice(BUDGETS,p=PROBS))
            seed=int(rng.integers(0,2**31-1))
            if stage=='memory':
                pred,base,delta,_=runtime.memory(model,c,budget,seed)
                ce=F.smooth_l1_loss(pred,y);residual=y-base.detach()
                loss=ce+.1*correlation_loss(pred,y)+.1*F.smooth_l1_loss(delta,residual)+.1*correlation_loss(delta,residual)
                loss=loss+.001*delta.square().mean()
            else:
                details=runtime.query(model,c,budget,seed,stage,return_details=True)
                pred,delta=details[1],details[3]
                if stage=='graph':loss=F.mse_loss(pred,y)+.1*correlation_loss(pred,y)
                else:
                    loss=F.smooth_l1_loss(pred,y)+.1*correlation_loss(pred,y)
                    # Same stochastic forward supplies prediction and correction.
                    loss=loss+.001*delta.square().mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite '+stage+' objective')
            opt.zero_grad(set_to_none=True);loss.backward()
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):raise RuntimeError('Frozen module received gradients')
            torch.nn.utils.clip_grad_norm_(params,CLIP_NORM);opt.step();losses.append(loss.item())
        row=dict(epoch=epoch,train_loss=float(np.mean(losses)))
        if epoch%VALIDATE_EVERY==0 or epoch==EPOCHS[stage]:
            metric=evaluate(model,cases['validation'],labels,runtime,stage,stage!='graph')
            row['validation_PCC']=metric
            if metric>best:best=metric;best_state=state_cpu(model);best_epoch=epoch
            print(folder.name,stage,epoch,'validation',metric,flush=True)
            write(folder/'progress.json',dict(stage=stage,**row))
        history.append(row)
    model.load_state_dict(best_state)
    for name,p in model.named_parameters():
        if name in frozen_before and not torch.equal(p.detach().cpu(),frozen_before[name]):raise RuntimeError('Frozen weights changed')
    save_stage(folder,stage,model,history,best_epoch,best)
    write(folder/(stage+'_freeze_audit.json'),dict(status='passed',frozen_parameter_tensors=len(frozen_before),
        frozen_weights_identical=True,test_expression_access=False))
    return model.eval()


def make_memory(adapter,dims):
    return QMemST(adapter,dims,train_adapter=False,latent_dim=ARCH['latent_dim'],token_dim=ARCH['token_dim'],hidden_dim=ARCH['hidden_dim'],
        heads=ARCH['heads'],dropout=ARCH['dropout'],use_cross_section_geometry=True,geometry_weight_init=1.,geometry_bandwidth_k=ARCH['geometry_bandwidth_k'],
        use_content_attention=True,use_reference_graph=True,direction_specific_attention=True,
        query_budget_conditioning=True,use_latent_readout=True,use_expression_readout=True).to(DEVICE)

def main():
    global SEED, EPOCHS, DEVICE, MASK_SEEDS, PROBS, VALIDATE_EVERY, ARCH
    global TRANSLATOR_LR, LATER_LR, WEIGHT_DECAY, CLIP_NORM, BATCH_SIZE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--manifest', required=True,
        help='JSON list of case_id, patient, split, observations and truth paths')
    parser.add_argument('--output', required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--epochs',type=int,help='Override every stage for a small smoke run')
    parser.add_argument('--threads',type=int,default=1)
    args=parser.parse_args()
    config=read_config(args.config); setup=config.get('training',{})
    ARCH.update({key:config[key] for key in ARCH if key in config})
    TRANSLATOR_LR=float(setup.get('translator_lr',.001));LATER_LR=float(setup.get('later_lr',.0003))
    WEIGHT_DECAY=float(setup.get('weight_decay',1e-5));CLIP_NORM=float(setup.get('clip_norm',5.))
    BATCH_SIZE=int(setup.get('batch_size',128))
    if config.get('query_transform','log1p')!='log1p' or config.get('reference_transform','log1p')!='log1p':
        parser.error('This six-stage trainer implements the final log1p tTMA1 protocol')
    torch.set_num_threads(args.threads)
    SEED=int(setup.get('seed',2021)); DEVICE=torch.device(args.device)
    EPOCHS.update(setup.get('epochs',{}))
    if args.epochs is not None:
        if args.epochs<1: parser.error('--epochs must be positive')
        EPOCHS={name:args.epochs for name in EPOCHS}
    PROBS=tuple(setup.get('budget_probabilities',PROBS))
    MASK_SEEDS=tuple(setup.get('validation_mask_seeds',MASK_SEEDS))
    VALIDATE_EVERY=int(setup.get('validate_every',5))
    manifest=Path(args.manifest).resolve(); records=read(manifest)
    groups={s:{str(r['patient']) for r in records if r['split']==s} for s in ['train','validation','test']}
    if any(groups[a]&groups[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):
        raise ValueError('Patient splits overlap')
    cases={'train':[],'validation':[]}; labels={}
    for record in records:
        split=record['split']
        if split=='test': continue
        if split not in cases: raise ValueError('Unknown split: '+str(split))
        case_id=str(record['case_id'])
        if case_id in labels: raise ValueError('Repeated case ID')
        with np.load(manifest.parent/record['observations'],allow_pickle=False) as z:
            o=Observed(z['raw_source'].copy(),z['positions'].copy(),
                       z['raw_reference_target'].copy(),z['reference_positions'].copy())
            if 'source_genes' in z and z['source_genes'].astype(str).tolist()!=config['source_genes']:
                raise ValueError('Source gene order mismatch')
            if 'target_genes' in z and z['target_genes'].astype(str).tolist()!=config['target_genes']:
                raise ValueError('Target gene order mismatch')
        with np.load(manifest.parent/record['truth'],allow_pickle=False) as z:
            labels[case_id]=z['labels'].copy() if 'labels' in z else z['log_target'].copy()
        if o.raw_source.shape[1]!=config['panel_dims']['A'] or labels[case_id].shape!=(len(o.raw_source),config['panel_dims']['B']):
            raise ValueError('Prepared dimensions differ from configuration')
        cases[split].append(Case(case_id,str(record['patient']),split,o))
    if not cases['train'] or not cases['validation']:
        raise ValueError('Training and validation cases are both required')
    folder=Path(args.output);folder.mkdir(parents=True,exist_ok=True)
    # Metadata is fitted on training observations only.
    stats=fit_depth(cases['train']);write(folder/'depth_stats.json',stats)
    runtime=Runtime(cases['train']+cases['validation'],stats)
    dims=config['panel_dims'];seed_all()
    translator=train_translator(folder,cases,labels,runtime,dims)
    seed_all();graph=train_stage(folder,'graph',QuerySpatialGraph(translator,ARCH['latent_dim'],ARCH['dropout']).to(DEVICE),cases,labels,runtime)
    seed_all();output=train_stage(folder,'output_adapter',QueryBudgetAdapter(graph,ARCH['latent_dim'],dims,ARCH['hidden_dim'],ARCH['dropout']).to(DEVICE),cases,labels,runtime)
    seed_all();adapter=train_stage(folder,'mask_depth',QueryObservationAdapter(output,dims,ARCH['latent_dim'],ARCH['hidden_dim'],ARCH['mask_dim'],ARCH['dropout'],False).to(DEVICE),cases,labels,runtime)
    seed_all();model=train_stage(folder,'memory',make_memory(adapter,dims),cases,labels,runtime)
    result=dict(config);result.pop('_directory',None)
    result['checkpoint']='memory.pt';result['depth_stats']=stats
    result.setdefault('training',{})['epochs']=EPOCHS
    for field in ['example','truth','training_manifest']:result.pop(field,None)
    write(folder/'inference.json',result)
    write(folder/'training_complete.json',dict(seed=SEED,epochs=EPOCHS,
        training_patients=sorted(groups['train']),validation_patients=sorted(groups['validation']),
        test_data_loaded=False,checkpoint_sha256=sha(folder/'memory.pt')))
    print('Training complete:',folder/'memory.pt',flush=True)


if __name__=='__main__':
    main()
