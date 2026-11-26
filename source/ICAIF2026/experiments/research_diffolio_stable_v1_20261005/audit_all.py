"""Execute independently authored arithmetic against every sealed account.
The original checker is preserved byte-for-byte. This wrapper selects registeredfee0 controls
and aggregates maximum errors by field; no engine/allocator imports.
"""
import json,re,sys,hashlib,importlib.util,time,copy
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('independent_authored_checker',H/'independent_verification_corrected.py');v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
oldspec=importlib.util.spec_from_file_location("immutable_independent_checker",H/"independent_verification.py");oldv=importlib.util.module_from_spec(oldspec);oldspec.loader.exec_module(oldv)
class CompactAudit(v.Audit):
 def equal(self,got,expected,key):
  n=len(self.failures);short=re.sub(r'^\d+\.','',key.rsplit(':',1)[-1]);short=re.sub(r'^mark\d+\.','mark.',short)
  super().equal(got,expected,short)
  if len(self.failures)>n:self.failures[-1]=key

def main():
 audit=CompactAudit();archive=H/'versions/pre_temporal_close_carry';folders=sorted(x.parent for x in (H/'accounts').glob('*/sealed.json'))+sorted(x.parent for x in (archive/'accounts').glob('*/sealed.json'))
 fixtures={}
 for root in [archive/'missing_execution_fixture',H/'verification/missing_execution_fixture',H/'verification/missing_held_overnight_fixture']:
  fp=root/'fixture.json'
  if fp.exists():
   f=v.read(fp);folder=root/'accounts'/Path(f['account']).name
   assert (folder/'sealed.json').exists();folders.append(folder);fixtures[str(folder)]=(root,f)
 report={'code_sha256':v.digest(Path(__file__)),'independently_authored_core_sha256':v.digest(H/'independent_verification.py'),'executed_reference_sha256':v.digest(H/'independent_verification_corrected.py'),'authorship_note':'Immutable independentworker base for archivedaccounts; rootamended ONLY close-before-overnight chronology for newaccounts, pendingfinal independentfinancialreview.','tolerances':{'absolute':v.ATOL,'relative':v.RTOL},'arithmetic_cases':v.arithmetic_cases(),'account_paths':[str(p) for p in folders],'accounts':[],'controlled_fixtures':[],'failures':audit.failures,'maxerrors':audit.maxerrors}
 try:
  audit.require(bool(folders),'no sealed accounts');raw=H.parents[1]/'data/raw/hourly_market_data_2021_2026.parquet';prices=v.Prices(H,audit,raw)
  for folder in folders:
   try:
    ref=oldv if archive in folder.parents else v
    expected_fee=0. if folder.name.endswith('_cost0') else .001;ref.FEE=expected_fee;audit.require(v.read(folder/'summary.json')['fee_rate']==expected_fee,str(folder)+': registeredfee');seal=v.read(folder/'sealed.json')
    for n,s in seal['artifact_hashes'].items():audit.require(v.digest(folder/n)==s,str(folder)+': sealed hash '+n)
    selected=prices
    if str(folder) in fixtures:
     root,f=fixtures[str(folder)];selected=copy.copy(prices);selected.fields={k:x.copy() for k,x in prices.fields.items()};audit.require(selected.fields['open'][f['row'],f['symbol_index']]==f['original_price'],'fixture.original_price');selected.fields['open'][f['row'],f['symbol_index']]=np.nan
     with np.load(root/'quotes.npz') as qq:
      for k,field in enumerate(['open','high','low','close','volume']):audit.equal(qq['quotes'][:,:,k],selected.fields[field],'controlled_fixture.'+field)
     report['controlled_fixtures'].append({'actual_account_path':str(folder),'original_record':f})
    rows=v.read(folder/'rounds.json')
    for a,b in zip(rows,rows[1:]):audit.equal(a['end_nav'],b['pre_nav'],str(folder)+':consecutive_endpoint_pre_nav')
    result=ref.check_account(folder,selected,audit);result['reference_version']='immutable_original' if ref is oldv else 'root_temporal_carry_amendment';report['accounts'].append(result)
   except Exception as exc:audit.failures.append(str(folder)+': '+repr(exc))
 except Exception as exc:audit.failures.append(repr(exc))
 report['passed']=not audit.failures;report['accounts_checked']=len(report['accounts']);print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False));return 0 if report['passed'] else 1
if __name__=='__main__':sys.exit(main())
