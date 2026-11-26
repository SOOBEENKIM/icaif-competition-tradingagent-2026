"""Read-only: all current comparison accounts, protected files and code.

No fit, forecast generation, optimizer, trading account, external request, write.
"""
import json,numpy as np,pandas as pd
from common import H,R,sha
from verify_direct import check_account
def main():
    fix=R/'experiments/div_feasible_gate_v1_20261005';folders=set()
    for root in [H,fix]:
        reg=json.loads((root/'preregistration.json').read_text())
        assert all(sha(root/k)==v for k,v in reg['source_hashes'].items())
        assert all(sha(p)==v for p,v in reg['protected_hashes'].items())
        manifest=json.loads((root/'final_manifest.json').read_text())
        assert all(sha(root/k)==v for k,v in manifest['files'].items())
        assert json.loads((root/'verification.json').read_text())['passed']
        df=pd.read_csv(root/'comparison.csv',dtype={'window':str})
        folders.update(df.source_dir.tolist())
        folders.update(str(p.parent) for p in (root/'accounts').glob('*/sealed.json'))
    with np.load(H/'quotes.npz') as z:q=z['quotes'];ix={t:i for i,t in enumerate(z['times'])}
    checks=[check_account(__import__('pathlib').Path(p),q,ix) for p in sorted(folders)]
    print(json.dumps({'passed':True,'accounts':len(checks),'rounds':sum(c['rounds'] for c in checks),
      'maximum_NAV_error':max(max(c['errors']['pre_nav'],c['errors']['end_nav']) for c in checks),
      'new_fits':0,'new_forecasts':0,'new_accounts':0,'file_writes':0},ensure_ascii=False))
if __name__=='__main__':main()
