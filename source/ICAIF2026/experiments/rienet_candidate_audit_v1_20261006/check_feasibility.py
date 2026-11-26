"""Read-only source/runtime feasibility. No optimizer step or trading account."""
from pathlib import Path
import datetime, hashlib, json, sys, time
import numpy as np
from scipy.optimize import minimize

H = Path(__file__).resolve().parent
R = H.parents[1]
sys.path.insert(0, str(H / 'upstream' / 'src'))
from rienet_torch import RIEnetLayer, variance_loss_function
from fgdpo_core import AttentionLSTM
import torch

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run():
    start = time.monotonic()
    contract = json.loads((H / 'verification_contract.json').read_text())
    assert not (H / 'feasibility_result.json').exists(), 'No repeat execution'
    torch.set_num_threads(2)
    torch.manual_seed(20261006)
    with np.load(R / 'experiments/div_component_audit_v1_20261005/quotes.npz', allow_pickle=False) as z:
        ts, quotes, symbols = z['times'], z['quotes'], z['symbols']
    days, first = np.unique(np.asarray([t[:10] for t in ts]), return_index=True)
    opens = quotes[first, :, 0]
    returns = opens[1:] / opens[:-1] - 1
    origin = '2023-10-02'
    ix = np.flatnonzero((days[1:] < origin) & np.isfinite(returns).all(axis=1))[-180:]
    assert len(ix) == 180
    past = returns[ix]
    # Shape check only. Filtering complete rows is NOT a production missing-data policy.
    x = torch.tensor(past.T[None], dtype=torch.float32)
    model = RIEnetLayer(output_type=['weights', 'covariance', 'precision'])
    model.eval()
    out = model(x)  # forward 1: untrained, CPU, no checkpoint
    w = out['weights'][0, :, 0].detach().numpy().astype(float)
    cov = out['covariance'][0].detach().numpy().astype(float)
    precision = out['precision'][0].detach().numpy().astype(float)
    assert np.isfinite(cov).all() and np.linalg.eigvalsh(cov).min() > 0
    cov_sym = (cov + cov.T) / 2
    exact = np.linalg.solve(cov_sym, np.ones(30)); exact /= exact.sum()
    gmv_error = float(np.max(np.abs(w - exact)))
    assert gmv_error < 2e-4, gmv_error
    inverse_error = float(np.max(np.abs(cov @ precision - np.eye(30))))
    assert inverse_error < 2e-3, inverse_error
    # Long-only is a QP, not clipping the analytic long-short output.
    qpcov = cov_sym / np.trace(cov_sym) * 30
    qp = minimize(lambda a: float(a @ qpcov @ a), np.full(30, 1/30),
                  jac=lambda a: 2*qpcov @ a, method='SLSQP',
                  bounds=[(0, .3)]*30,
                  constraints=[{'type':'eq', 'fun':lambda a: a.sum()-1,
                                'jac':lambda a: np.ones(30)}],
                  options={'ftol':1e-11, 'maxiter':300})
    assert qp.success and qp.x.min() > -1e-9 and qp.x.max() <= .3+1e-9
    assert abs(qp.x.sum()-1) < 1e-9
    grad = 2*qpcov @ qp.x
    interior = (qp.x > 1e-7) & (qp.x < .3-1e-7)
    level = np.median(grad[interior])
    residual = np.where(qp.x <= 1e-7, np.maximum(0, level-grad),
                        np.where(qp.x >= .3-1e-7, np.maximum(0, grad-level), abs(grad-level)))
    assert residual.max() < 1e-4
    # Meaningful backward check; no parameter update, no fitted model.
    ycov = torch.tensor((np.cov(past[-5:].T, ddof=1)*252)[None], dtype=torch.float32)
    loss = variance_loss_function(ycov, out['weights']).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    cfg = json.loads((H / 'fgdpo_upstream/config/hparams.json').read_text())['nn_models']['AttentionLSTM']['model']
    direct = AttentionLSTM(input_size=30, num_stocks=30, **cfg)
    direct.eval()
    a = torch.tensor(past[None], dtype=torch.float32)
    direct_weights = direct(a)  # forward 2
    assert direct_weights.shape == (1,30) and torch.isfinite(direct_weights).all()
    assert torch.all(direct_weights >= 0) and abs(direct_weights.sum().item()-1) < 1e-6
    # Past-input causality check: changing all future quotes cannot alter this input.
    mutated = opens.copy(); mutated[days >= origin] *= 10
    alt = mutated[1:]/mutated[:-1]-1
    assert np.array_equal(alt[ix], past)
    out2 = model(torch.tensor(alt[ix].T[None], dtype=torch.float32))  # forward 3
    dw2 = direct(torch.tensor(alt[ix][None], dtype=torch.float32))  # forward 4
    assert torch.equal(out2['weights'], out['weights']) and torch.equal(dw2, direct_weights)
    assert time.monotonic()-start < contract['limits']['wall_seconds']
    changed = [p for p,s in contract['protected_hashes'].items() if digest(R/p) != s]
    assert not changed, changed
    result = {
        'status':'SOURCE_RUNTIME_FEASIBLE_NOT_TRAINED_OR_FINANCIALLY_EVALUATED',
        'origin':origin, 'last_input_return_end':str(days[ix[-1]+1]),
        'input_returns_shape':list(x.shape), 'input_complete_row_filter_only_for_numerical_check':True,
        'device':'CPU', 'torch_version':torch.__version__,
        'rienet':{'input_shape':list(x.shape),'covariance_shape':list(cov.shape),
                  'unconstrained_weight_shape':list(w.shape), 'negative_unconstrained_weights':int((w<0).sum()),
                  'gmv_reconstruction_max_error':gmv_error, 'inverse_max_error':inverse_error,
                  'long_only_qp_kkt_max_residual':float(residual.max()),
                  'backward_all_gradients_finite':True, 'parameter_count':sum(p.numel() for p in model.parameters())},
        'attention_lstm':{'input_shape':list(a.shape),'output_shape':list(direct_weights.shape),
                          'author_default_configuration':cfg,
                          'parameter_count':sum(p.numel() for p in direct.parameters()),
                          'test_input_is_returns_only_not_paper_251_features':True},
        'future_mutation_input_and_output_invariant':True,
        'protected_files_unchanged':len(contract['protected_hashes']),
        'execution_counts':{'fits':0,'accounts':0,'neural_forward_calls':4,'backward_checks':1,'llm_calls':0,'workers':0},
        'wall_seconds':time.monotonic()-start,
        'no_financial_score_or_trained_forecast_claimed':True,
        'script_sha256':digest(Path(__file__)),
    }
    (H / 'feasibility_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    run()
