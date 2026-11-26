from pathlib import Path
import sys,json,torch,pandas as pd
R=Path.cwd();O=R/'outputs/ICAIF2026_모의대회';sys.path.insert(0,str(O/'agent'));import replay
z=json.loads((O/'results.json').read_text());torch.set_num_threads(4);scenarios,e,c,obs=replay.load_data()
for scenario,schedule in scenarios.items():
 new=replay.account('diffolio_LW_RISK25',scenario,schedule,e,c,obs)
 z['accounts']=[new if r['policy']=='diffolio_LW_RISK25' and r['scenario']==scenario else r for r in z['accounts']]
z['four_participant_comparisons']=[]
for scenario in scenarios:
 current=[x for x in z['accounts'] if x['scenario']==scenario];controls=[x for x in current if x['policy'] in replay.NAMES[:3]]
 for x in current[3:]:z['four_participant_comparisons'].append(dict(scenario=scenario,candidate=x['policy'],cohort=replay.rank(controls+[x])))
replay.dump(O/'results.json',z);replay.dump(O/'progress.json',z['accounts']);pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,dict)} for r in z['accounts']]).to_csv(O/'모델별_성능.csv',index=False)
allrows=[]
for c in z['four_participant_comparisons']:
 for pos,x in enumerate(c['cohort'],1):allrows.append(dict(comparison_candidate=c['candidate'],position=pos,**{k:v for k,v in x.items() if not isinstance(v,dict)}))
pd.DataFrame(allrows).to_csv(O/'4자_모의대회_순위.csv',index=False)
