import json,time
from common import H,R,V4,PARENT,ADAPT,write,sha,now
from signals import PARAMS

def main():
    assert not (H/'preregistration.json').exists(),'Already registered'
    start=time.monotonic()
    protected=json.loads((V4/'preregistration.json').read_text())['protected_hashes']
    for p in V4.rglob('*'):
        if p.is_file():protected[str(p)]=sha(p)
    source={p.name:sha(p) for p in H.glob('*.py')}
    windows=json.loads((PARENT/'evaluation_windows.json').read_text())
    windows={k:v for k,v in windows.items() if k.startswith(('2024_','2025_'))}
    write('evaluation_windows.json',windows)
    definitions={
      'B0':'cash only; reused', 'B1':'stocks only 1/30 each, buy and hold; reused',
      'B2':'stocks only 1/30 daily rebalance; reused',
      'EW31_HOLD':'cash and 30 stocks each 1/31 initially, then hold quantities',
      'EW31_DAILY':'cash and 30 stocks each 1/31 at every R1',
      'TREND1':'previous completed equal-weight 30-stock daily return>0: buy basket on transition; <=0: sell on transition; otherwise hold',
      'STOCK_ONLY':'frozen SHRINK predictions; equality stock sum=1; cost-aware GOP, partial25 after first full allocation, adaptive uniform mix',
      'BASE':'v3 existing Diffolio before mean correction; reused',
      'CURRENT':'v4 SHRINK mean-corrected Diffolio, original allocation; reused',
      'BINARY':'same SHRINK; total cash on danger, remain cash until recovery; forces risk reduction even when economic gain gate says HOLD',
      'SCALED':'same SHRINK; cap=min(vol target/realized vol, remaining drawdown budget, trend cap), increases <=25pp/day; immediately scale down when above cap',
      'MATCHED':'uniform stocks with same SCALED decision-day stock exposure targets; daily target rebalances, holding-day targets use SCALED previous-close exposure; matched target, not identical realized intraday risk'}
    reg={'started_utc':now().isoformat(),'scope':'user-authorized allocation/risk correction and fixed comparisons; no retraining/LLM/live submission',
         'limits':{'accounts':112,'fits':0,'origins':0,'wall_seconds':3600,'heavy_concurrent':1},
         'seeds':[20261004,20261005],'protected_hashes':protected,'source_hashes':source,
         'definitions':definitions,'risk_parameters':PARAMS,'cohort':list(definitions),
         'parameter_basis':'one prespecified research configuration; 20-day volatility/trend, 60-day trailing drawdown, 10% annual volatility and 10% drawdown budget are design choices, not competition or paper constants; NO tuning on 2024/2025',
         'evaluation':'2024 annual+4 previous 15-day windows; unchanged settings carried to already-seen 2025 annual+4 windows. Not untouched holdout.',
         'primary_questions':['Does risk cap reduce observed drawdown and exposure?','Does post-cost Sharpe improve without return/turnover deterioration?','Does model stock selection add value versus matched exposure uniform stocks?'],
         'decision':'report all four metrics and seed consistency; no forced composite rank win; no automatic replace based on a single metric',
         'fees':.001,'asset_cap':.30,'initial_nav':1000000.,'R1_only':True,
         'new_accounts_planned':{'EW31_HOLD':10,'EW31_DAILY':10,'TREND1':10,'STOCK_ONLY':20,'BINARY':20,'SCALED':20,'MATCHED':20,'regression_smoke':2},
         'preservation':'all protected parent results, data, checkpoints and v4 files preserved; only new directory/doc written',
         'caveats':['hourly price proxies not official minute execution','time, price adjustment, dividends and macro vintages inherited/unconfirmed','thresholds designed after seeing earlier failures, not pristine ex ante experiment','market proxy is completed 30-stock equal-weight basket, not S&P500','no news or LLM; no ensemble']}
    write('preregistration.json',reg);write('execution_ledger.json',{'actual':{'accounts':0,'fits':0,'origins':0},'events':[]})
    print('REGISTERED',len(protected),'protected files',round(time.monotonic()-start,2),'seconds',flush=True)
if __name__=='__main__':main()
