"""Regression checks against saved paper predictions, not implementation copies."""
from pathlib import Path
import unittest
from io import BytesIO
import numpy as np
import torch
from qmem_st.data import read_config,resolve,load_observations,visible_ids
from qmem_st.predict import load_model,predict
from qmem_st.analysis import expression_moments

ROOT=Path(__file__).resolve().parents[1]


class ReleaseRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_frozen_checkpoint_predictions(self):
        for panel in ['breast','lung']:
            config=read_config(ROOT/'configs'/('ttma1_'+panel+'.json'))
            model=load_model(config)
            observed=load_observations(resolve(config,config['example']),config)
            with np.load(ROOT/'examples'/('expected_'+panel+'_core104.npz'),allow_pickle=False) as expected:
                for budget in [1.,.5,.25,.1]:
                    actual=predict(model,observed,config,budget,9021,chunk=137)
                    for method in ['QMem-ST','Query']:
                        np.testing.assert_allclose(actual[method],expected[str(budget)+'__'+method],atol=5e-6,rtol=0)

    def test_hidden_gene_poisoning_and_chunk_invariance(self):
        config=read_config(ROOT/'configs/ttma1_breast.json');model=load_model(config)
        observed=load_observations(resolve(config,config['example']),config)
        baseline=predict(model,observed,config,.25,9021,chunk=73)
        visible=visible_ids(213,.25,9021);hidden=np.setdiff1d(np.arange(213),visible)
        changed={k:v.copy() for k,v in observed.items()};changed['raw_source'][:,hidden]=np.nan
        actual=predict(model,changed,config,.25,9021,chunk=211)
        for method in ['QMem-ST','Query']:
            np.testing.assert_allclose(actual[method],baseline[method],atol=5e-6,rtol=0)

    def test_gene_identity_order_is_checked(self):
        config=read_config(ROOT/'configs/ttma1_breast.json')
        observed=load_observations(resolve(config,config['example']),config)
        for field in ['source_genes', 'target_genes']:
            with self.subTest(field=field, problem='missing'):
                fields = {key: value for key, value in observed.items() if key != field}
                with BytesIO() as buffer:
                    np.savez_compressed(buffer, **fields)
                    buffer.seek(0)
                    with self.assertRaisesRegex(ValueError, 'Missing observation fields: ' + field):
                        load_observations(buffer, config)
            with self.subTest(field=field, problem='wrong order'):
                fields = dict(observed, **{field: observed[field][::-1]})
                with BytesIO() as buffer:
                    np.savez_compressed(buffer, **fields)
                    buffer.seek(0)
                    with self.assertRaisesRegex(ValueError, field + ' identities/order'):
                        load_observations(buffer, config)

    def test_mean_variance_profiles_match_frozen_figure(self):
        import pandas as pd
        config=read_config(ROOT/'configs/ttma1_breast.json')
        model=load_model(config)
        observed=load_observations(ROOT/'examples/ttma1_breast_core149.npz',config)
        with np.load(ROOT/'examples/ttma1_breast_core149_truth.npz',allow_pickle=False) as z:truth=z['labels'].copy()
        result=predict(model,observed,config,1.,9021)
        frozen=pd.read_csv(ROOT/'paper_data/figure2D_moments.csv')
        for method in ['Query','QMem-ST']:
            moments=expression_moments(result[method],truth)
            for statistic in ['mean','variance']:
                expected=frozen[frozen.method.eq(method)&frozen.statistic.eq(statistic)&frozen.series.eq('Predicted')]
                expected=expected.set_index('gene').loc[config['target_genes'],'value'].to_numpy()
                np.testing.assert_allclose(moments[statistic],expected,atol=2e-6,rtol=0)


if __name__=='__main__':unittest.main()
