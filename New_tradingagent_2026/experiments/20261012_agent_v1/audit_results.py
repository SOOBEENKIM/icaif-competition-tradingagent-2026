"""실행기와 별도로 저장 원장의 체결·수수료·네 지표·자료 시각을 재계산합니다."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiment_core import HERE, METRICS, save, sha

def audit(folder):
    ledger = json.loads((folder/'ledger.json').read_text())
    payload = json.loads((folder/'metrics_input.json').read_text())
    summary = json.loads((folder/'summary.json').read_text())
    previous_cash, previous_shares = 1e6, np.zeros(30)
    returns, ratios = [], []
    checks = 0
    max_error = 0.
    for x in ledger:
        q0, q1 = np.array(x['shares_before']), np.array(x['shares'])
        px, ep = np.array(x['prices']), np.array(x['endpoint_prices'])
        c0, c1 = x['cash_before'], x['cash']
        assert np.allclose(q0, previous_shares, rtol=0, atol=1e-8)
        assert abs(c0-previous_cash)<1e-7
        gross = float(np.abs(q1-q0)@px)
        before, end = float(c0+q0@px), float(c1+q1@ep)
        errors = [abs(x['traded_notional']-gross), abs(x['fee']-.001*gross),
                  abs(c1-(c0-(q1-q0)@px-.001*gross)), abs(before-x['nav_before']), abs(end-x['nav_after_period'])]
        assert max(errors)<1e-6, errors
        max_error = max(max_error, *errors)
        assert c1>=-1e-7 and q1.min()>=-1e-9
        if x['action']=='HOLD':
            assert np.array_equal(q1,q0) and c1==c0 and gross==0
        else:
            actual = q1*px/(c1+q1@px)
            assert np.allclose(actual,x['weights'],rtol=0,atol=1e-10)
            assert actual.max()<=.3+1e-10 and actual.sum()<=1+1e-10
        cutoff = pd.Timestamp(x['deadline'])
        for item in x.get('detail',{}).get('evidence',[]):
            assert pd.Timestamp(item['available_at']) < cutoff
            checks += 1
        if 'prompt' in x.get('detail', {}):
            import hashlib
            assert hashlib.sha256(x['detail']['prompt'].encode()).hexdigest()==x['detail']['input_sha256']
        returns.append(end/before-1)
        ratios.append(gross/before)
        previous_cash, previous_shares = c1,q1
        checks += 8
    values = np.asarray([p['nav'] for p in payload['valuation_points']])
    independent = {'cumulative_return': values[-1]/values[0]-1,
                   'sharpe_ratio': float(42*np.mean(returns)/np.std(returns,ddof=1)) if np.std(returns,ddof=1)>0 else 0.,
                   'maximum_drawdown': float(np.max(1-values/np.maximum.accumulate(values))),
                   'turnover': float(np.mean(ratios))}
    deltas = {k:independent[k]-summary[k] for k in METRICS}
    assert max(abs(v) for v in deltas.values())<1e-9, deltas
    update_path = folder/'policy_updates.json'
    if update_path.exists():
        for update in json.loads(update_path.read_text()):
            end = update['feedback']['최종관측종점']
            if end:
                assert pd.Timestamp(end)+pd.Timedelta(minutes=15)<pd.Timestamp(update['deadline'])
                checks += 1
    result = {'status':'통과','checks':checks,'periods':len(ledger),'metric_deltas':deltas,
              'max_account_error_usd':max_error,'files_sha256':{p.name:sha(p) for p in folder.glob('*.json') if p.name!='audit.json'},
              'independence':'같은 주 agent가 별도 수식으로 재계산. 독립 하위 agent 검토를 수행했다고 주장하지 않음'}
    save(folder/'audit.json',result)
    return result

def main():
    results = {}
    for path in sorted((HERE/'results').glob('*/*/summary.json')):
        results[str(path.parent.relative_to(HERE))] = audit(path.parent)
    protected = json.loads((HERE/'preservation_before.json').read_text())
    mismatches = [p for p,h in protected.items() if sha(p)!=h]
    assert not mismatches, mismatches
    save(HERE/'audit_summary.json',{'status':'통과','results':results,'preserved_files':len(protected),
                                  'preservation_mismatches':mismatches,'official_orders':0,'paid_api_calls':0})
    print(json.dumps({'status':'계좌·시점·원본 보존 검산 통과','evaluations':len(results),
                       'checks':sum(x['checks'] for x in results.values()),'preserved_files':len(protected)},ensure_ascii=False))

if __name__=='__main__':
    main()
