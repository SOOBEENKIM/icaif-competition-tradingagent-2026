from pathlib import Path
import shutil
R=Path.cwd();A=R/'outputs/ICAIF2026_모의대회/agent';P=Path('/Users/soobeenkim/Projects/ICAIF2026/experiments/diffolio_risk_attribution_v6_20261005')
for n in ['competition.json','universe.json','schedule.json']:shutil.copyfile(R/'work/competition/starter-kit'/n,A/n)
# Preserve the original allocation expressions, with local relative imports.
V=A/'diffolio_policy';V.mkdir(exist_ok=True);(V/'__init__.py').touch()
for n in ['allocators.py','allocators_gradient.py','original_risk_policy.py','risk_policy.py']:
 t=(P/n).read_text().replace('from agent import constrained','from .validation import constrained').replace('from allocators import','from .allocators import').replace('from allocators_gradient import','from .allocators_gradient import').replace('from original_risk_policy import','from .original_risk_policy import')
 (V/n).write_text(t)
t=(P/'agent.py').read_text();t=t[t.index('def constrained'):t.index('def decision')];(V/'validation.py').write_text('import numpy as np\n'+t)
(A/'requirements.txt').write_text('numpy\npandas\nscipy\nscikit-learn\ntorch\njsonschema\nrequests\n')
