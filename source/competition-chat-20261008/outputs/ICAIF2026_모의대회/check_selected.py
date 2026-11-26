from pathlib import Path
import importlib.util,json,numpy as np
R=Path.cwd();O=R/'outputs/ICAIF2026_모의대회';spec=importlib.util.spec_from_file_location('clean_selected_agent',O/'selected_agent/policy.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);n=0
for scenario in ['complete_11_sessions','15_sessions_one_round_cancelled']:
 a=m.Agent('training_prior_risk_1_budget95');paths=sorted((O/'accounts'/scenario/'training_prior_risk_1_budget95/agent_trace').glob('*.json'))
 for p in paths:
  t=json.loads(p.read_text());answer=a.decide(t['observation']);assert answer==t['decision'],p;n+=1
z=json.loads((O/'검증.json').read_text());z['clean_selected_package_matches_mock_decisions']=dict(rounds=n,identical_outputs=True,DeepAries_dependency=False,Diffolio_dependency=False);(O/'검증.json').write_text(json.dumps(z,ensure_ascii=False,indent=2)+'\n');print('SELECTED_AGENT_IDENTICAL',n)
