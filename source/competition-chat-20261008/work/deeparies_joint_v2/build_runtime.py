"""Prepare local runner; no HTTP calls or uploads by this script."""
from pathlib import Path
import shutil,json
R=Path.cwd();H=R/'work/deeparies_joint_v2';B=H/'submission_prototype';B.mkdir(exist_ok=True);A=R/'outputs/ICAIF2026_모의대회/selected_agent'
for name in ['kit','schemas']:
 shutil.copytree(A/name,B/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
for name in ['account_adapter.py','competition.json','universe.json','profile99-production.json','schedule.json','prior.json']:
 shutil.copy2(A/name,B/name)
for name in ['models','layers']:
 shutil.copytree(R/'work/DeepAries'/name,B/'deeparies_modules'/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copytree(R/'work/DeepAries/utils',B/'deeparies_modules/utils',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
s=(H/'model.py').read_text();s=s.replace("R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'work/DeepAries'))","R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'deeparies_modules'))")
(B/'model.py').write_text(s)
s=(H/'joint.py').read_text();start=s.index('class Joint(');end=s.index('\ndef state(')
(B/'joint_model.py').write_text('from pathlib import Path\nimport numpy as np,torch\nfrom model import Encoder\nR=Path(__file__).resolve().parent\nH=R\nHD=np.array([1,1,5,20],float)\n'+s[start:end]+'\n')
s=(H/'hybrid_joint.py').read_text().replace('from joint import Joint,H,R,HD','from joint_model import Joint,H,R,HD').replace("R/'outputs/ICAIF2026_모의대회/agent/prior.json'","R/'prior.json'")
(B/'hybrid_joint.py').write_text(s)
s=(A/'policy.py').read_text().split('\nclass Agent:')[0];(B/'base_optimizer.py').write_text(s)
(B/'requirements.txt').write_text('torch>=2.6\nnumpy\npandas\nscipy\nhttpx\njsonschema\n')
print('LOCAL_RUNTIME_SCAFFOLD_READY')
