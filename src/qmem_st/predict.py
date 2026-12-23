"""Checkpoint prediction with observed-only inputs and bounded retrieval memory."""
from pathlib import Path
import argparse
import json
import math
import numpy as np
import torch
from .data import read_config, resolve, load_observations, observed_arrays, neighbours, reference_count_scale
from .model import build_model


def load_model(config, device='cpu'):
    model = build_model(config).to(device)
    path = resolve(config, config['checkpoint'])
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)
    if 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def predict(model, observed, config, fraction=1., seed=9021, chunk=256,
            shuffled=False, return_readouts=False):
    device = next(model.parameters()).device
    tensor = lambda a: torch.as_tensor(a, device=device)
    value, mask, depth = observed_arrays(observed['raw_source'], fraction, seed,
                                        config.get('query_transform','log1p'))
    stats = config.get('depth_stats', {'mean':0.,'std':1.})
    depth = (depth-stats['mean'])/max(stats['std'], 1e-6)
    x, mask, depth = map(tensor, (value, mask, depth))
    pos, rpos = observed['positions'], observed['reference_positions']
    k = config.get('graph_k', 8)
    qnn = tensor(neighbours(pos, k, config.get('graph_method','dense')))
    rnn = tensor(neighbours(rpos, k, config.get('graph_method','dense')))
    scale = reference_count_scale(observed,fraction,seed) if config.get('reference_calibration') == 'visible_source_capture_area' else 1.
    raw_reference = observed['raw_reference_target']*scale
    ref = tensor(np.log1p(raw_reference) if config.get('reference_transform','log1p') == 'log1p'
                 else raw_reference.astype(np.float32))
    if shuffled:
        order = np.random.default_rng(int(config.get('shuffle_seed',7901+int(seed)+104*1009))).permutation(len(ref))
        ref = ref[tensor(order)]
    source = config.get('source_panel','A')
    target = 'B' if source == 'A' else 'A'
    adapter = model.query_graph
    if config.get('observation_adapter', True):
        adapter.set_observation_context(source, mask, depth)
    try:
        state, base, _, _ = adapter.spatial_state(x, source, qnn, query_gene_fraction=fraction)
    finally:
        if config.get('observation_adapter', True):
            adapter.clear_observation_context()
    mem, deviation = model._reference_state(ref, target, rnn)
    nq, nr = len(state), len(mem)
    if not nq or not nr:
        raise ValueError('Query and reference must contain spots')
    projected = lambda module: module[target] if model.direction_specific_attention else module
    q = projected(model.query_projection)(state).view(nq, model.heads, model.head_dim)
    key = projected(model.key_projection)(mem).view(nr, model.heads, model.head_dim)
    value = projected(model.value_projection)(mem).view(nr, model.heads, model.head_dim)
    temperature = projected(model.log_temperature).exp().clamp(.05,20.)
    # Center both coordinate sets with one translation, preserving all distances.
    center = pos.mean(0)
    qpos, rpos = tensor(pos-center), tensor(rpos-center)
    kth = []
    for start in range(0,nq,chunk):
        distances = torch.cdist(qpos[start:start+chunk], rpos).square()
        kth.append(torch.topk(distances, k=min(model.geometry_bandwidth_k,nr),
                             dim=1,largest=False).values[:,-1])
    sigma2 = torch.cat(kth).median().clamp_min(1e-6)
    predictions, readouts = [], {'Full_readout':[], 'Geometry_readout':[], 'Content_readout':[]}
    for start in range(0,nq,chunk):
        stop = min(nq,start+chunk)
        distances = torch.cdist(qpos[start:stop],rpos).square()
        content = torch.einsum('qhd,rhd->qhr',q[start:stop],key)/(math.sqrt(model.head_dim)*temperature)
        geometry = model.geometry_log_weight.exp().clamp(0.,20.)*(-distances/(2*sigma2)).unsqueeze(1)
        score = (content if model.use_content_attention else torch.zeros_like(content))
        if model.use_cross_section_geometry:
            score = score+geometry
        weights = torch.softmax(score,dim=-1)
        retrieved = torch.einsum('qhr,rhd->qhd',weights,value).reshape(stop-start,model.latent_dim)
        if not model.use_latent_readout:
            retrieved = torch.zeros_like(retrieved)
        transport = weights.mean(1)@ref
        if not model.use_expression_readout:
            transport = torch.zeros_like(transport)
        b = base[start:stop]
        spot = model.spot_projection(torch.cat([state[start:stop],retrieved],dim=1)).unsqueeze(1)
        token = spot+model.gene_embeddings[target].weight.unsqueeze(0)
        token = token+model.value_projection_gene(torch.stack([b,transport,transport-b],dim=-1))
        if model.query_budget_conditioning:
            token = token+model.query_budget_projection(token.new_full((len(b),1),float(fraction))).unsqueeze(1)
        if model.local_centered_memory:
            local = weights.mean(1)@deviation
            token = token+model.local_deviation_projection[target](local.unsqueeze(-1))
        correction = model.heads_out[target](model.decoder(token)).squeeze(-1)
        predictions.append((b+correction).cpu().numpy())
        if return_readouts:
            readouts['Full_readout'].append((weights.mean(1)@ref).cpu().numpy())
            readouts['Content_readout'].append((torch.softmax(content,dim=-1).mean(1)@ref).cpu().numpy())
            readouts['Geometry_readout'].append((torch.softmax(geometry[:,0],dim=-1)@ref).cpu().numpy())
    result = {'QMem-ST':np.concatenate(predictions),'Query':base.cpu().numpy()}
    if return_readouts:
        result.update({key:np.concatenate(blocks) for key,blocks in readouts.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--input', help='Observed-only NPZ; defaults to the configured example')
    parser.add_argument('--output', required=True)
    parser.add_argument('--fraction', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=9021)
    parser.add_argument('--chunk', type=int, default=256)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--readouts', action='store_true')
    parser.add_argument('--shuffled', action='store_true')
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if args.chunk <= 0:
        parser.error('--chunk must be positive')
    torch.set_num_threads(args.threads)
    config = read_config(args.config)
    if not args.input and 'example' not in config:
        parser.error('--input is required for a newly trained model configuration')
    data = load_observations(args.input or resolve(config,config['example']),config)
    results = predict(load_model(config,args.device),data,config,args.fraction,args.seed,
                      args.chunk,args.shuffled,args.readouts)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output, **results)
    print(json.dumps({'output':args.output,'shape':list(results['QMem-ST'].shape),
                      'fraction':args.fraction,'seed':args.seed}))


if __name__ == '__main__':
    main()
