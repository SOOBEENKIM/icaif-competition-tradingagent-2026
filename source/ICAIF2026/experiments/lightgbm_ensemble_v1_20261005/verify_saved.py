"""Read-only verification, valid after the experiment's computation deadline.

Zero fits, predictor calls, trading accounts and external requests. No writes.
"""
from pathlib import Path
import json,numpy as np
from common import H,R,V6,BUNDLE,BASE,read,sha
from verify_direct import check_account

def main():
    reg=read('preregistration.json');assert all(sha(H/k)==v for k,v in reg['source_hashes'].items())
    final=read('final_manifest.json');assert all(sha(H/k)==v for k,v in final['files'].items())
    assert all(sha(p)==v for p,v in reg['protected_files'].items())
    preserved=json.loads((BUNDLE/'preservation_manifest.json').read_text())
    assert all(sha(p['destination'])==p['sha256'] for p in preserved)
    relocated=json.loads((BUNDLE/'runtime_relocation_manifest.json').read_text())
    assert all(sha(p['file'])==p['new_hash'] for p in relocated)
    before=json.loads((R/'reports/cleanup_keep_v6_20261005/v6_before.json').read_text())
    assert all(sha(V6/k)==v['sha256'] for k,v in before.items())
    z=np.load(H/'quotes.npz');q=z['quotes'];ix={t:i for i,t in enumerate(z['times'])}
    folders=sorted((H/'accounts').glob('*/sealed.json'))+sorted((V6/'accounts').glob('DIV_*/sealed.json'))+sorted((BASE/'accounts').glob('*/sealed.json'))
    checks=[check_account(p.parent,q,ix) for p in folders]
    assert read('verification.json')['passed'] and read('combined_process_check.json')['passed']
    print(json.dumps({'passed':True,'accounts':len(checks),'rounds':sum(a['rounds'] for a in checks),'maximum_NAV_error':max(max(a['errors']['pre_nav'],a['errors']['end_nav']) for a in checks),'new_fits':0,'new_predictor_calls':0,'new_accounts':0,'file_writes':0},ensure_ascii=False))
if __name__=='__main__':main()
