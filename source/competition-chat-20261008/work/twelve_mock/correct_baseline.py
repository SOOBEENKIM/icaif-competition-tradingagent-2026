from pathlib import Path
import shutil
R=Path.cwd();O=R/'outputs/ICAIF2026_모의대회';A=O/'agent';old=Path('/Users/soobeenkim/Documents/Codex/2026-10-02/codex-thread-01a0f7fc-406d-7d13-9040/work/div_numeric_sleeve_v11_20261007/policy.py')
s=old.read_text();part=s[s.index('def VALIDATE'):s.index('# Isolated loaded')]
(A/'diffolio_policy/exact.py').write_text('import numpy as np\nfrom scipy.optimize import minimize,LinearConstraint\n'+part)
p=A/'policy.py';s=p.read_text();s=s.replace('from diffolio_policy.validation import constrained','from diffolio_policy.validation import constrained\nfrom diffolio_policy.exact import VALIDATE as baseline_validate,exact_gop\nfrom diffolio_policy import risk_policy as _rp,original_risk_policy as _orp\n_rp.validate=baseline_validate;_orp.validate=baseline_validate;_orp.gop=exact_gop')
start=s.index('def reserve_target');end=s.index('\nclass Agent',start);part=s[start:end].replace('constrained(','baseline_validate(');s=s[:start]+part+s[end:]
s=s.replace('if w is not None:w=constrained(w)',"if w is not None:w=baseline_validate(w) if self.name=='diffolio_LW_RISK25' else constrained(w)")
p.write_text(s)
arc=O/'attempt_02_before_baseline_solver_alignment';arc.mkdir(exist_ok=True)
for scenario in ['complete_11_sessions','15_sessions_one_round_cancelled']:
 dest=arc/scenario;dest.mkdir(exist_ok=True);shutil.move(str(O/'accounts'/scenario/'diffolio_LW_RISK25'),str(dest/'diffolio_LW_RISK25'))
for name in ['results.json','모델별_성능.csv','4자_모의대회_순위.csv']:shutil.copyfile(O/name,arc/name)
