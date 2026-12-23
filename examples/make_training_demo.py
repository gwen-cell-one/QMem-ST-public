"""Generate synthetic counts for a quick six-stage training smoke run."""
from pathlib import Path
import argparse,json
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results/training_demo_data')
    parser.add_argument('--config', default='configs/ttma1_breast.json')
    args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    source = np.asarray(config['source_genes'], dtype=str)
    target_genes = np.asarray(config['target_genes'], dtype=str)
    rng=np.random.default_rng(2021);records=[]
    for i,split in enumerate(['train','train','validation'],1):
        rate=rng.uniform(.5,4,(40,1));raw=rng.poisson(rate,size=(40,len(source))).astype(np.float32)
        target=rng.poisson(rate,size=(40,len(target_genes))).astype(np.float32)
        ref=rng.poisson(rng.uniform(.5,4,(37,1)),size=(37,len(target_genes))).astype(np.float32)
        np.savez_compressed(out/f'case{i}.npz',raw_source=raw,positions=rng.normal(size=(40,2)).astype(np.float32),
            raw_reference_target=ref,reference_positions=rng.normal(size=(37,2)).astype(np.float32),
            source_genes=source, target_genes=target_genes)
        np.savez_compressed(out/f'truth{i}.npz',labels=np.log1p(target))
        records.append(dict(case_id=str(i),patient='synthetic'+str(i),split=split,
                            observations=f'case{i}.npz',truth=f'truth{i}.npz'))
    # A deliberately unavailable test path verifies that training ignores test records.
    records.append(dict(case_id='4',patient='synthetic_test',split='test',
                        observations='must_not_be_opened.npz',truth='must_not_be_opened_truth.npz'))
    (out/'manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print(out/'manifest.json')


if __name__=='__main__':main()
