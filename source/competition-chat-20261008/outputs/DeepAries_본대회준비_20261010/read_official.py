"""Read validation metrics/ledger and official preflight; never uploads."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'agent'))
from kit.original_client import OriginalSession,AutomationError,load_profile,write_private_json
class ReadOnlySession(OriginalSession):
    def _request(self,method,url,**kwargs):
        if method!='GET':raise AutomationError('Read-only session forbids mutations')
        return super()._request(method,url,**kwargs)
def main():
    c=json.loads((ROOT/'private/runtime_secrets.json').read_text())
    credentials=ROOT.parent/'DeepAries_지속개선/agent/manual_private/team_credentials.json'
    with ReadOnlySession(profile=load_profile(ROOT/'agent/profile99-production.json'),token=c['CODABENCH_TOKEN'],credentials=credentials,checkpoint=ROOT/'private/read_api_checkpoint.json',timeout=15) as s:
        s._preflight()
        for name,fn in [('validation_metrics',lambda:s.metrics('validation')),('validation_ledger',lambda:s.ledger('validation')),('validation_account',lambda:s.portfolio('validation')),('official_account',lambda:s.portfolio('official')),('live_schedule',s.schedule)]:
            try:
                value=fn();write_private_json(ROOT/'private'/f'{name}.json',value)
                print(json.dumps({'status':'READ_OK','resource':name,'keys':list(value) if isinstance(value,dict) else 'list','uploads':0}),flush=True)
            except AutomationError as e:print(json.dumps({'status':'READ_FAILED','resource':name,'error':str(e),'uploads':0}),flush=True)
if __name__=='__main__':
    try:main()
    except AutomationError as e:print(json.dumps({'status':'READ_FAILED','error':str(e),'uploads':0}))
    except Exception as e:print(json.dumps({'status':'LOCAL_READ_FAILED','error_type':type(e).__name__,'uploads':0}))
