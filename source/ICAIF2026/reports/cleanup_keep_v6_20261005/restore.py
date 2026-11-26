"""Restore the exact cleanup move plan, refusing every overwrite."""
from pathlib import Path
import json,os,argparse
p=argparse.ArgumentParser();p.add_argument('--restore',action='store_true');a=p.parse_args()
plan=json.loads((Path(__file__).parent/'move_plan.json').read_text())
for e in plan:
    assert not Path(e['source']).exists(), 'Would overwrite: '+e['source']
    assert Path(e['trash']).exists(), 'Missing trash entry: '+e['trash']
if not a.restore:
    print('Restore plan checked. Pass --restore to move these exact entries back.');raise SystemExit
done=[]
try:
    for e in plan:
        Path(e['source']).parent.mkdir(parents=True,exist_ok=True);os.rename(e['trash'],e['source']);done.append(e)
except BaseException:
    for e in reversed(done):os.rename(e['source'],e['trash'])
    raise
print('Restored',len(done),'items; preserved v6 bundle/results remain in place.')
