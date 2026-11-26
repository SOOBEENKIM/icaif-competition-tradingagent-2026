"""현재 원장에서 관측한 진행과 최근 속도만 표시합니다. 미래 성과를 추정하지 않습니다."""
import json
from datetime import datetime,timezone,timedelta
from pathlib import Path
HERE=Path(__file__).resolve().parent
now=datetime.now(timezone(timedelta(hours=9)))
out={'as_of_kst':now.isoformat(),'training':{},'completed_evaluations':[]}
for p in sorted((HERE/'models').glob('*/history.jsonl')):
    rows=[]
    for line in p.read_text().splitlines():
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:pass
    if not rows:continue
    recent=rows[-20:];first,last=recent[0],recent[-1]
    rate=(last['elapsed_seconds']-first['elapsed_seconds'])/max(1,last['step']-first['step'])
    complete=(p.parent/'training_complete.json').exists()
    out['training'][p.parent.name]={'updates':last['step'],'target':686,'seconds_per_update_recent':round(rate,2),
      'last_update_age_seconds':round(now.timestamp()-p.stat().st_mtime,1),
      'estimated_training_end_kst':None if complete else (now+timedelta(seconds=rate*(686-last['step']))).isoformat(),
      'status':'완료' if complete else '진행 중',
      'nonzero_reward_variation_recent':sum(r['reward_std']>1e-8 for r in recent),
      'mean_trade_trajectories_recent':round(sum(r['trade_trajectories'] for r in recent)/len(recent),2),
      'nonzero_route_gradient_recent':sum(r['route_gradient_norm']>1e-8 for r in recent),
      'mean_kl_recent':round(sum(r['mean_action_kl'] for r in recent)/len(recent),6)}
for p in sorted((HERE/'results').glob('*/*/summary.json')):
    if p.parent.name in ['cash','equal_buy_hold','momentum_buy_hold','legacy_candidate']:continue
    d=json.loads(p.read_text());out['completed_evaluations'].append({k:d.get(k) for k in ['period','arm','seed','cumulative_return','sharpe_ratio','maximum_drawdown','turnover']})
for p in sorted((HERE/'jobs').glob('*/status.json')):
    d=json.loads(p.read_text())
    if d.get('status')=='실패 또는 부분 완료':
        reason=HERE/'diagnostics/untrained_interruption.json'
        if d.get('job')=='untrained' and reason.exists():
            out['intentionally_interrupted_evaluation']={
                'job':'untrained','returncode':d['stages'][-1]['returncode'],
                'reason':json.loads(reason.read_text())['reason'],
                'remaining_periods':[period for period in ['2024_Q4','legacy_2026']
                                     if not (HERE/'results'/period/'untrained/summary.json').exists()]}
        elif (HERE/'immediate_stop.json').exists() and d.get('job','').startswith('seed'):
            out.setdefault('user_stopped_jobs',[]).append({'job':d['job'],'returncode':d['stages'][-1].get('returncode')})
        else:out.setdefault('job_failures',[]).append(d)
    for s in d.get('stages',[]):
        if s.get('status')=='실행 중' and (s.get('stage')=='evaluate' or s.get('period')):
            log=p.parent/(f"{s['period']}.log" if s.get('period') else 'evaluate.log')
            last_progress=None
            if log.exists():
                for line in reversed(log.read_text().splitlines()):
                    try:value=json.loads(line)
                    except json.JSONDecodeError:continue
                    if value.get('stage')=='평가':last_progress=value;break
            out.setdefault('evaluation_progress',[]).append({'job':d['job'],'last_progress':last_progress})
if (HERE/'immediate_stop.json').exists():
    stop=json.loads((HERE/'immediate_stop.json').read_text())
    out['user_requested_stop']=stop.get('status')
    stopped={f"seed{v['seed']}" for v in stop.get('partial_training',[])}
    for name,value in out['training'].items():
        if name in stopped and value['status']!='완료':
            value['status']='사용자 요청으로 중단'
            value['estimated_training_end_kst']=None
print(json.dumps(out,ensure_ascii=False,indent=2))
