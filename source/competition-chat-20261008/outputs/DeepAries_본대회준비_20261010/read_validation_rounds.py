from read_official import ROOT,ReadOnlySession,load_profile,write_private_json,AutomationError
import json
def main():
 c=json.loads((ROOT/'private/runtime_secrets.json').read_text())
 with ReadOnlySession(profile=load_profile(ROOT/'agent/profile99-production.json'),token=c['CODABENCH_TOKEN'],credentials=ROOT.parent/'DeepAries_지속개선/agent/manual_private/team_credentials.json',checkpoint=ROOT/'private/read_api_checkpoint.json',timeout=15) as s:
  schedule=json.loads((ROOT/'private/live_schedule.json').read_text());out=[]
  for r in schedule['rounds']:
   if r['phase']!='validation':continue
   v=s.round(r['id']);out.append(v)
   print(json.dumps({'round':r['id'],'keys':list(v),'execution_keys':list(v.get('execution',{})) if isinstance(v.get('execution'),dict) else None}),flush=True)
  write_private_json(ROOT/'private/validation_round_details.json',out)
if __name__=='__main__':
 try:main()
 except AutomationError as e:print('Read failed:',str(e))
 except Exception as e:print('Local failure:',type(e).__name__)
