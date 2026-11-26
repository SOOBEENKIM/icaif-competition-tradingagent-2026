from pathlib import Path
import json, hashlib, pandas as pd, numpy as np, shutil
ROOT=Path.cwd(); O=ROOT/'work/twelve_mock'; A=ROOT/'outputs/ICAIF2026_모의대회/agent'
OLD=Path('/Users/soobeenkim/Documents/Codex/2026-10-02/codex-thread-01a0f7fc-406d-7d13-9040/work')
D=Path('/Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007')
B=D/'twelvedata_user_runs/20261008T081847404121Z_collect'
syms='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()
raw=pd.read_json(B/'inputstore/daily_ohlcv.jsonl',lines=True); audit=[]; dest=O/'icaif2026_validation_raw_twelve';dest.mkdir(exist_ok=True)
for s in syms:
 p=OLD/'icaif2026_validation_raw_20261007_replay'/f'{s}_1day_eligible.csv'
 f=pd.read_csv(p,parse_dates=['datetime']).set_index('datetime')
 td=raw[raw.symbol==s].copy();td.index=pd.to_datetime(td.session_date)
 td=td[['open','high','low','close','volume']].sort_index()
 assert td.index.is_unique and len(td)==75 and np.isfinite(td.to_numpy()).all()
 common=f.index.intersection(td.index)
 audit.append(dict(symbol=s,overlap=len(common),max_close_relative_difference=float(abs(f.loc[common,'close']/td.loc[common,'close']-1).max())))
 # Older cached daily history ONLY before the start of the newly collected daily input.
 f=pd.concat([f[f.index<td.index[0]],td]).sort_index();f.index.name='datetime';f.to_csv(dest/f'{s}_1day_eligible.csv')
 assert f.index[-1]==pd.Timestamp('2026-10-07')
source=(OLD/'icaif2026_latest_prepare.py').read_text()
source=source.replace("ROOT=Path(__file__).resolve().parents[1]",f"ROOT=Path({str(O)!r})")
source=source.replace("PUBLIC=ROOT/'work/icaif2026_public_factors_20261007'",f"PUBLIC=Path({str(OLD/'icaif2026_public_factors_20261007')!r})")
source=source.replace("RAW=ROOT/'work'/('icaif2026_validation_raw_'+args.run_id)",f"RAW=Path({str(dest)!r})")
(O/'build_diffolio_inputs.py').write_text(source)
(O/'splice_audit.json').write_text(json.dumps(audit,indent=2))
# Portable copies of already fitted model dependencies, not a new fit.
P=Path('/Users/soobeenkim/Projects/ICAIF2026/models/diffolio_v6_DIV')
M=A/'diffolio';M.mkdir(exist_ok=True);(M/'__init__.py').touch()
shutil.copytree(P/'runtime',M/'runtime',dirs_exist_ok=True)
for name in ['fits/final_20261005/checkpoint.pt','mean_heads/final_20261005/head.npz','mean_heads/final_20261005/completed.json','calibration/20261005.json']:
 dest=M/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(P/name,dest)
UP=A/'deeparies_modules';UP.mkdir(exist_ok=True)
for folder in ['models','layers','utils']:
 shutil.copytree(ROOT/'work/DeepAries'/folder,UP/folder,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
for seed in [20261008,20261009]:
 shutil.copyfile(ROOT/f'work/deeparies_r1_development/fits/state_aux_seed_{seed}/checkpoint.pt',A/f'ppo_{seed}.pt')
shutil.copyfile(ROOT/'work/deeparies_training_prior/prior.json',A/'prior.json')
shutil.copytree(ROOT/'work/competition/starter-kit/kit',A/'kit',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
# Schema directories need their relative location preserved for kit.contracts.
shutil.copytree(ROOT/'work/competition/starter-kit/schemas',A/'schemas',dirs_exist_ok=True)
print(json.dumps(dict(symbols=30,new_daily_rows=len(raw),max_overlap_relative_error=max(x['max_close_relative_difference'] for x in audit))))
