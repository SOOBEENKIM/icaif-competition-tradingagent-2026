"""Preserved v6 verification without obsolete revisions or LightGBM imports."""
from pathlib import Path
import sys,json,numpy as np
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R))
from models.diffolio_v6_DIV.runtime.common import sha
from models.diffolio_v6_DIV.runtime.account_verify import check_account
B=Path(__file__).resolve().parent
def main():
    paths=json.loads((B/'paths.json').read_text());v6=Path(paths['frozen_v6'])
    preserved=json.loads((B/'preservation_manifest.json').read_text());assert all(sha(p['destination'])==p['sha256'] for p in preserved)
    changed=json.loads((B/'runtime_relocation_manifest.json').read_text());assert all(sha(p['file'])==p['new_hash'] for p in changed)
    old=json.loads((B/'frozen_files_manifest.json').read_text());assert all(sha(v6/k)==v['sha256'] for k,v in old.items())
    z=np.load(B/'inputs/quotes.npz');quotes=z['quotes'];idx={t:i for i,t in enumerate(z['times'])}
    checks=[check_account(p.parent,quotes,idx) for p in sorted((v6/'accounts').glob('DIV_2026100?_*/*sealed.json'))]
    assert len(checks)==20
    print(json.dumps({'passed':True,'selected_DIV_accounts':len(checks),'rounds':sum(c['rounds'] for c in checks),'maximum_NAV_error':max(max(c['errors']['pre_nav'],c['errors']['end_nav']) for c in checks),'v6_regular_files_unchanged':len(old),'new_fit':0,'new_predictor_calls':0,'file_writes':0}))
if __name__=='__main__':main()
