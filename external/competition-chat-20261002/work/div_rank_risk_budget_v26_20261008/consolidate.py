"""Final measured comparison from sealed JSON; no fits, accounts or API requests."""
from pathlib import Path
import sys,json,html
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from study import common
L=common.load('v26_report_rank',HERE.parent/'div_continued_research_20261007/league.py')

def own(folder,kind,blocks=True):
    out=[]
    for p in (HERE.parent/folder/'accounts').glob(kind+'_*/summary.json'):
        x=common.read(p)
        if ('block' in x['window'])!=blocks:continue
        seal=common.read(p.parent/'sealed.json');assert common.sha(p)==seal['summary.json']
        out.append(dict(x,source_summary=str(p),source_sha256=seal['summary.json']))
    return out

def main():
    refs=[r for n in L.COHORTS['preserved_fixed9'] for r in L.rows(n,True)]
    new=own(HERE.name,'LW_RISK25');assert len(new)==88
    joint=own('div_final_order_v22_20261008','LW_FINAL_JOINT')
    pool=own('div_seed_pool_v24_20261008','POOL_LW')
    assert len(joint)==88 and len(pool)==44
    allr=[]
    for x in new:
        w,s=x['window'],x['seed']
        base=[r for r in refs if r['window']==w and r['seed'] in (0,s)]
        for cname,extra in [('preregistered_fixed10',[]),('completed_comparisons_fixed12',
          [r for r in joint if r['window']==w and r['seed']==s]+[r for r in pool if r['window']==w])]:
            rows=base+[x]+extra
            assert len(rows)==(10 if not extra else 12) and len({r['candidate'] for r in rows})==len(rows)
            for mode in ('exact','materiality'):
                a=L.rank(pd.DataFrame(rows),mode);a['paired_seed']=s;a['cohort']=cname;a['mode']=mode;allr.append(a)
    ranks=pd.concat(allr,ignore_index=True)
    ranks.to_csv(HERE/'all_comparisons_ranks.csv',index=False)
    metrics=['score','position','CR','Sharpe','MDD','turnover','fees','avg_stock_exposure']
    m=ranks.groupby(['cohort','mode','paired_seed','candidate'])[metrics].mean()
    m.to_csv(HERE/'all_comparisons_mean.csv')
    annual=[]
    for n in ('BASE','LW_PAST','cash','equal_buy_hold'):
        annual.extend(r for r in L.rows(n,False) if r['window'].endswith('annual') or r['window']=='2026_ytd')
    annual+= [r for r in own(HERE.name,'LW_RISK25',False) if r['window'].endswith('annual') or r['window']=='2026_ytd']
    pd.DataFrame(annual).to_csv(HERE/'annual_comparison.csv',index=False)
    primary=ranks[(ranks.cohort=='preregistered_fixed10')&(ranks['mode']=='exact')]
    comparison=[]
    for seed in common.SEEDS:
        g=primary[primary.paired_seed==seed]
        c=g[g.candidate=='LW_RISK25'].set_index('window');b=g[g.candidate=='LW_PAST'].set_index('window').loc[c.index]
        comparison.append({'seed':seed,'windows':44,'new_mean_score':float(c.score.mean()),
            'old_mean_score':float(b.score.mean()),'new_mean_position':float(c.position.mean()),
            'old_mean_position':float(b.position.mean()),'rank_improved':bool(c.score.mean()<b.score.mean()),
            'position_improved':bool(c.position.mean()<b.position.mean()),
            'return_change':float((c.CR-b.CR).mean()),'sharpe_change':float((c.Sharpe-b.Sharpe).mean()),
            'mdd_change':float((c.MDD-b.MDD).mean()),'turnover_change':float((c.turnover-b.turnover).mean()),
            'active_windows':int((c.trade_rounds>0).sum()),'avg_dollar_stock_exposure_at_initial_capital':float(c.avg_stock_exposure.mean()*1e6)})
    assert all(c['rank_improved'] and c['position_improved'] for c in comparison)
    for cohort in ('preregistered_fixed10','completed_comparisons_fixed12'):
        for mode in ('exact','materiality'):
            for seed in common.SEEDS:
                z=m.loc[(cohort,mode,seed)]
                assert z.loc['LW_RISK25','score']<z.loc['LW_PAST','score']
                assert z.loc['LW_RISK25','position']<z.loc['LW_PAST','position']
    cycles=[]
    folders=['div_final_order_v22_20261008','div_horizon_lw_v23_20261008','div_seed_pool_v24_20261008','div_online_calibration_v25_20261008',HERE.name]
    for folder in folders:
        v=common.read(HERE.parent/folder/'independent_verification.json');assert v['status']=='PASS'
        cycles.append(dict(folder=folder,**v))
    rv=common.read(HERE/'agent_verification.json');assert rv['status']=='PASS'
    evidence={'status':'VERIFIED_RETROSPECTIVE_RANK_IMPROVEMENT','candidate':'LW_RISK25',
      'primary_cohort':L.COHORTS['preserved_fixed9']+['LW_RISK25'],'comparisons':comparison,
      'what_changed':'Fixed cash reserve500000->750000 USD; active initial risk capital500000->250000; means, seeds, covariance, decision frequency and safety logic unchanged.',
      'predictive_alpha_improved':False,'all_four_metrics_improved':False,'new_unseen_holdout':False,
      'actual_official_competition_score':None,'all_history_previously_seen':True,
      'materiality_diagnostic_passed':True,'completed_comparisons_fixed12_passed':True,
      'cash_score_better_on_overall_average':True,'different_average_positions_vs_average_rank_score':True,
      'completed_accounts':sum(x['accounts'] for x in cycles),'failed_account_attempts':sum(x['failed_account_attempts'] for x in cycles),
      'rounds_verified':sum(x['rounds'] for x in cycles),'max_money_error_usd':max(x['max_money_error_usd'] for x in cycles),
      'max_metric_error':max(x['max_metric_error'] for x in cycles),'new_fits':0,'new_neural_inference':0,'new_llm_posts':0,
      'production_changed':False,'uploads':0,'llm_role':'Existing actual API connection retained; shadow audit only. LLM financial veto was not qualified and is not credited for this improvement.',
      'causal_online_calibration':common.read(HERE.parent/'div_online_calibration_v25_20261008/matured_label_audit.json'),
      'limits':['Hourly open proxy is not official one-minute fill replication.','Historical macro/factor point-in-time public vintages remain uncertified.','Repeatedly seen historical windows and many previous searches; exploratory bootstrap is not search-corrected.','Latest sealed input ends2026-10-06 and is ineligible for first2026-10-08validation slot.','Not an automatic operating-config replacement or an official submission.']}
    common.dump(HERE/'final_evidence.json',evidence)
    common.dump(HERE/'cycle_review.json',{'status':evidence['status'],'rank_improvement_verified':True,'sizing_only':True,'all_metrics_improved':False,'not_official_rank':True,'stop_more_sizing_grid':True,'original_preserved':True})
    text='''Diffolio LW_RISK25 — 2026-10-08 검증 결과

개선된 것은 예측기의 정확도가 아니라 위험 자본 배분과 대회식 종합 점수입니다.
기존 최선 LW_PAST의 고정 현금 예비금50만 달러를75만 달러로 늘려, 최초 주식 운용 가능 자금을50만→25만 달러로 줄였습니다. 신경망·seed·예측 평균·공분산 추정·매수 조건·비중25% 반영·위험 시 현금 전환은 그대로입니다. 실제 주식 배분은25%를 항상 투자한다는 의미가 아닙니다.

같은10개 구성,2024~2026의44개 연속15거래일 구간, 두 seed를 각각 동일하게 비교했습니다. 수익률·Sharpe는 높은 값, MDD·turnover는 낮은 값에 좋은 순위를 부여한 뒤 네 순위를 평균했습니다. 각각의 구간 내 동률 처리는 공식 정의를 따랐고,44개 구간 평균은 연구용 집계입니다.
'''
    for c in comparison:
        text+=f"\nseed{c['seed']}: 네 지표 평균순위 {c['old_mean_score']:.6f}→{c['new_mean_score']:.6f}; 구간별 최종 등수의 평균 {c['old_mean_position']:.6f}→{c['new_mean_position']:.6f}. 거래가 있었던 구간 {c['active_windows']}/44. 평균 주식 노출은 초기100만 달러 기준 약{c['avg_dollar_stock_exposure_at_initial_capital']:,.0f}달러.\n"
    text+='''
수익률은 대체로 절반으로 낮아졌고 Sharpe도 소폭 낮아졌습니다. 반면 낙폭·거래량·수수료를 대략 절반으로 줄여, 네 지표를 동등하게 평가하는 종합 평균순위를 개선했습니다. 연간 수익률을 늘리는 개선으로 표현하면 잘못입니다. 현금의 전체 평균 점수도 아직 더 낮습니다. 평균 점수로 정렬한 등수와 각 구간에서 계산된 최종 등수의 평균은 서로 다릅니다.

재현 근거: fixed10_blocks_ranks.csv, fixed10_years.csv, annual_comparison.csv, all_comparisons_mean.csv, rank_evidence.json, independent_verification.json, agent_verification.json.
추가로 모든44구간 비교가 완료된 JOINT·seed pooling까지 포함한12개 동일 비교군과 소수점 효과를 완화한 별도 진단에서도 이전 최선 대비 개선을 확인했습니다. 이것은 이미 반복 조회한 과거 결과이며, 새로운 holdout 검증이나 실제 대회 등수 보장은 아닙니다.

이번 작업에서 최종 주문 최적화, 실제5일 예측·보유, 두 seed의 동등 결합, 과거에만 기반한 온라인 보정도 시험했습니다. 일관된 목표 개선을 확인하지 못한 결과와 실패 계좌1회는 보존했습니다. 실패 결과를 삭제하거나 매수 문턱만 낮추지 않았습니다.

LLM은 기존 실제 Camel Hub Gemini 연결을 유지하되 보조 위험 점검만 합니다. 이번 계좌 비교는 새 LLM/API 호출 없이, LLM이 금융 성과를 개선했다고 주장하지 않습니다. 실제 운영 어댑터와 과거 매매의24개 비중은 정확히 일치했습니다. LLM 오류·오래된 입력·중복 파일·HOLD 검사와30종목 제출 스키마 검사를 통과했습니다.

원본 데이터·checkpoint·기존 운영 설정49개 해시는 유지했습니다. 이번 새 계좌360개, 실패 시도1회, 전체 계산 검산 기록을 보존했습니다. 새 신경망 학습/추론/API/업로드는0입니다.75만 달러 예비금은 알려진 직전 종가 기준 목표이며 다음 체결 가격에서의 현금 금액을 보장하지 않습니다.

최신 준비 입력은 미국10월6일 장까지입니다. 첫 검증 라운드에는10월7일 완결 데이터와 최신 실제 계좌가 필요하며, 지금 저장한 리허설 JSON은 업로드할 수 없습니다. 공식1분봉 체결, 거시자료 과거 공개본 확인, 새로운 미래 시장 검증은 남아 있습니다.

재검산(새 학습·가상계좌 없음):
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /Users/soobeenkim/Projects/ICAIF2026/.venv-model-comparison/bin/python work/verify_div_improvements_20261008.py --all
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 /Users/soobeenkim/Projects/ICAIF2026/.venv-model-comparison/bin/python work/div_rank_risk_budget_v26_20261008/inspect_candidate.py
'''
    (HERE/'검증결과.txt').write_text(text)
    tables=[]
    for title,frame in [('44개15거래일 평균: seed05 / 같은10개 비교군',m.loc[('preregistered_fixed10','exact',20261005)].sort_values('score')),('연간 성과: seed05',pd.DataFrame(annual).query('seed in [0,20261005]').sort_values(['year','candidate']))]:
        frame=frame.copy()
        for k in ('CR','MDD','turnover','avg_stock_exposure'):
            frame[k]=frame[k].map(lambda v:f'{v*100:.4f}%')
        for k in ('score','position','Sharpe','fees'):
            if k in frame:frame[k]=frame[k].map(lambda v:f'{v:.4f}')
        keep=[k for k in ['year','candidate','score','position','CR','Sharpe','MDD','turnover','fees'] if k in frame]
        tables.append('<h2>'+html.escape(title)+'</h2>'+frame[keep].to_html(index='candidate' not in keep,escape=True))
    doc='<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Diffolio 위험자본 배분 검증</title><style>body{font:16px system-ui;margin:32px;color:#18212b;background:#fafbfc;max-width:1200px}h1{font-size:28px}pre{white-space:pre-wrap;line-height:1.65}table{border-collapse:collapse;font-size:14px;width:100%;background:white}td,th{padding:9px;border:1px solid #ccd3dd;text-align:right}h2{margin-top:32px;font-size:20px}.notice{padding:18px;background:#fff3ce}img{width:100%;height:auto}</style><h1>Diffolio LW_RISK25 — 위험 자본 배분 개선</h1><div class="notice">과거 대회식 종합 평균순위 개선. 예측력·수익률 증가를 뜻하지 않으며 공식 대회 순위가 아닙니다.</div>'+''.join(tables)+'<h2>수정과 검증</h2><pre>'+html.escape(text)+'</pre></html>'
    (HERE/'결과비교.html').write_text(doc)
    print('VERIFIED FINAL EVIDENCE',comparison,flush=True)

if __name__=='__main__':main()
