"""Accuracy/budget guarantees and independent activation/dimension policy."""
from pathlib import Path
import json
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from molresk.solvers import solve_kronecker_lbfgs, solve_spectral_krr_sherman_morrison
from molresk.selection import select_molresk_regime


def test_classifier_returns_measured_float64_stationarity():
    rng=np.random.default_rng(129)
    X=rng.normal(size=(180,24))*np.geomspace(.02,5.,24)
    y=(rng.random(180)<1/(1+np.exp(-X[:,:4].sum(1))))[:,None].astype(float)
    W,b,_,_,info=solve_kronecker_lbfgs(torch.tensor(X),y,np.ones_like(y,bool),C=20.,
         max_iter=1000,tol_change=1e-15,tol_grad=1e-11,convergence_tol=1e-9,return_diagnostics=True)
    residual=1/(1+np.exp(-(X@W.numpy()+b.numpy())))-y
    g=np.r_[((X.T@residual+W.numpy()/20.)/len(y)).ravel(),residual.mean(0)]
    assert W.dtype==b.dtype==torch.float64
    assert info['converged'] and info['precision']=='float64'
    assert np.max(np.abs(g))<=1e-9
    assert abs(info['gradient_inf']-np.max(np.abs(g)))<1e-12
    assert 0<info['iterations']<=1000


def test_insufficient_iteration_budget_is_not_silently_scored():
    rng=np.random.default_rng(4);X=torch.tensor(rng.normal(size=(120,18)),dtype=torch.float64)
    y=rng.integers(0,2,(120,1)).astype(float)
    with pytest.raises(RuntimeError,match='converg'):
        solve_kronecker_lbfgs(X,y,np.ones_like(y,bool),C=100.,max_iter=1,
            tol_grad=1e-12,convergence_tol=1e-12,require_convergence=True)
    *_,info=solve_kronecker_lbfgs(X,y,np.ones_like(y,bool),C=100.,max_iter=1,
         tol_grad=1e-12,convergence_tol=1e-12,require_convergence=False,return_diagnostics=True)
    assert not info['converged'] and info['iterations']<=1


def test_masked_coupling_gradient_and_unobserved_values():
    rng=np.random.default_rng(23);X=rng.normal(size=(90,12));y=rng.integers(0,2,(90,3)).astype(float)
    mask=rng.random(y.shape)>.2;Omega=np.array([[1.,.2,-.1],[.2,1.,.15],[-.1,.15,1.]])
    args=dict(C=4.,Omega_np=Omega,max_iter=1000,tol_grad=1e-11,convergence_tol=1e-9,return_diagnostics=True)
    w,b,_,_,info=solve_kronecker_lbfgs(torch.tensor(X),y,mask,**args)
    changed=y.copy();changed[~mask]=np.nan
    w2,b2,*_=solve_kronecker_lbfgs(torch.tensor(X),changed,mask,**args)
    np.testing.assert_allclose(w,w2,atol=1e-12);np.testing.assert_allclose(b,b2,atol=1e-12)
    vals,vec=np.linalg.eigh(Omega);H=vec@np.diag(np.sqrt(vals))@vec.T
    raw_w=w.numpy()@np.linalg.inv(H)
    res=(1/(1+np.exp(-(X@w.numpy()+b.numpy())))-y)*mask
    gw=(X.T@res@H+raw_w/4.)/mask.sum();gb=res.sum(0)/mask.sum()
    assert max(np.max(np.abs(gw)),np.max(np.abs(gb)))<=1e-9
    assert info['converged']


def test_precise_regression_agrees_with_closed_form():
    rng=np.random.default_rng(43);X=torch.tensor(rng.normal(size=(80,14)),dtype=torch.float64)
    y=rng.normal(size=(80,1));mean=y.mean();sd=y.std()
    wa,ba=solve_spectral_krr_sherman_morrison(X,None,torch.tensor((y[:,0]-mean)/sd),C=3.)
    wb,bb,*_=solve_kronecker_lbfgs(X,y,np.ones_like(y,bool),C=3.,is_reg=True,
        max_iter=1000,tol_grad=1e-12,convergence_tol=1e-10,tol_change=1e-15)
    np.testing.assert_allclose(X@wa+ba,X@wb+bb,atol=1e-7,rtol=1e-7)


def profiles(s8=.802,s16=.801,sinf=.8016):
    return {(eta,r):(score,1.,10.,score,score) for r,score in [(8,s8),(16,s16),(-1,sinf)] for eta in [.05,.15,.3,.6]}


def test_activation_margin_is_not_reapplied_between_dimensions():
    chosen=select_molresk_regime(profiles(),.8,1.,10.,.8,.8,delta_oof=.001,delta_dimension=0.)
    assert chosen[3]==8 and chosen[-1]=='finite_krylov'
    preferred_full=select_molresk_regime(profiles(),.8,1.,10.,.8,.8,delta_oof=.001,delta_dimension=.001)
    assert preferred_full[3]==-1
    fallback=select_molresk_regime(profiles(),.8,1.,10.,.8,.8,delta_oof=.003,delta_dimension=0.)
    assert fallback[2]==0. and fallback[-1]=='classical_fallback'


def test_dimension_preference_cannot_cross_back_below_activation_floor():
    chosen=select_molresk_regime(profiles(s8=.8012,s16=.799,sinf=.8009),.8,1.,10.,.8,.8,
                                   delta_oof=.001,delta_dimension=.001)
    assert chosen[3]==8 and chosen[4]>=.801


def test_separate_gates_on_the_six_saved_legacy_searches():
    fixture=Path(__file__).parent/'fixtures/six_split_legacy_profiles.json'
    records=json.loads(fixture.read_text())
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
    from run_unified_13task_val_upgrade import _hierarchical_parsimony_select
    for row in records:
        p={(x['eta'],x['r']):(x['score'],x['mu'],x['C'],x['lam'],x['oof'],x['val']) for x in row['profiles']}
        base=row['base'];oo=base.get('oof') or .5;va=base.get('val') or .5
        chosen,top=_hierarchical_parsimony_select(p,base['score_comb'],base['mu'],base['C'],oo,va,
                            (.05,.15,.3,.6),.001,delta_dimension=0.)
        if row['dataset']=='bbbp' and row['method']=='butina':
            assert chosen[3]==8 and chosen[2]==.05 and chosen[4]==.1
        else:assert chosen[2]==0.
        assert abs(top[0]-max(v[0] for v in p.values()))<1e-12
