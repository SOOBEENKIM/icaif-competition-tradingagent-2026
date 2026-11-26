"""해당 연구 세션의 실제 Codex role/call/완료 이벤트만 추출한다.

인증 파일·전체 세션·명령 출력은 복사하지 않는다. 암호화 메시지는 복호화하지 않는다.
"""
import datetime,hashlib,json,os,tomllib
from pathlib import Path
ROLES=('model_strategy','rules_reviewer','validation_reviewer')
TOOLS={'spawn_agent','followup_task','send_message','wait_agent','list_agents'}
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def safe_message(value):
    suspected=isinstance(value,str) and any(marker in value for marker in ('-----BEGIN PRIVATE KEY','-----BEGIN OPENSSH PRIVATE KEY','sk-proj-','github_pat_','AIza'))
    return ('[비밀값 의심 패턴으로 회신 내용 제외]' if suspected else value),bool(suspected)
def stamp(x):
    value=x.get('timestamp')
    if isinstance(value,str):return value
    sec=x.get('payload',{}).get('internal_chat_message_metadata_passthrough',{}).get('create_time')
    return datetime.datetime.fromtimestamp(sec,datetime.timezone.utc).isoformat() if sec else ''
def epoch(s):
    try:return datetime.datetime.fromisoformat(s.replace('Z','+00:00')).timestamp()
    except (ValueError,AttributeError):return 0
class Telemetry:
    def __init__(self,folder,root,parent_thread_id,since):
        self.folder=Path(folder);self.root=Path(root);self.parent=parent_thread_id;self.since=epoch(since)
        self.seen=set();self.records=[];self.output=self.folder/'agent-telemetry.jsonl'
        self.configs={}
        for role in ROLES:
            p=self.root/'lab/trading-lab/.codex/agents'/f'{role}.toml'
            value=tomllib.loads(p.read_text())['developer_instructions'].strip()
            self.configs[role]=digest(value)
    def capture(self):
        home=Path(os.environ.get('CODEX_HOME',str(Path.home()/'.codex')))
        files=[];sessions={}
        # 세션 첫 줄의 metadata만 먼저 확인한다. 다른 작업의 본문은 읽지 않는다.
        for p in (home/'sessions').glob('*/*/*/*.jsonl'):
            try:
                with p.open() as f:first=f.readline()
                obj=json.loads(first);meta=obj.get('payload',{});source=meta.get('source',{})
                spawn=source.get('subagent',{}).get('thread_spawn',{}) if isinstance(source,dict) else {}
                if meta.get('id')==self.parent or spawn.get('parent_thread_id')==self.parent and spawn.get('agent_role') in ROLES:
                    files.append((p,meta,spawn,first.rstrip('\n')))
            except (OSError,ValueError,AttributeError):continue
        candidates=[]
        for p,meta,spawn,first in files:
            path=spawn.get('agent_path','/root');sid=meta['id'];role=spawn.get('agent_role')
            rows=[]
            for i,line in enumerate(p.read_text().splitlines(),1):
                try:x=json.loads(line)
                except ValueError:continue
                ref={'log_file':p.name,'line':i,'record_sha256':digest(line)}
                rows.append((x,ref))
            instruction_ref=None
            if role:
                for x,ref in rows:
                    v=x.get('payload',{})
                    if x.get('type')=='response_item' and v.get('type')=='message' and v.get('role')=='developer':
                        for c in v.get('content',[]):
                            text=c.get('text','') if isinstance(c,dict) else ''
                            if digest(text.strip())==self.configs[role]:instruction_ref=ref
                event={'kind':'agent_metadata','event_id':'meta:'+sid,'timestamp':meta.get('timestamp',''),'parent_thread_id':self.parent,'thread_id':sid,'agent_path':path,'agent_role':role,'role_instructions_sha256':self.configs[role] if instruction_ref else None,'profile_loading_verified':instruction_ref is not None,'source_ref':{'log_file':p.name,'line':1,'record_sha256':digest(first)},'instructions_source_ref':instruction_ref}
                # 지시 주입이 아직 기록되지 않은 세션은 다음 수집에서 재확인한다.
                if instruction_ref is not None:candidates.append(event)
            sessions[path]={'thread_id':sid,'role':role}
            calls={};outputs={}
            for x,ref in rows:
                v=x.get('payload',{});t=stamp(x)
                if epoch(t)<self.since:continue
                if x.get('type')=='response_item' and v.get('type')=='function_call' and v.get('namespace')=='collaboration' and v.get('name') in TOOLS:
                    try:args=json.loads(v.get('arguments','{}'))
                    except ValueError:continue
                    calls[v['call_id']]=(v,args,t,ref)
                elif x.get('type')=='response_item' and v.get('type')=='function_call_output':outputs[v['call_id']]=(v,t,ref)
                elif role and x.get('type')=='event_msg' and v.get('type')=='task_complete' and isinstance(v.get('last_agent_message'),str):
                    text,secret_suspected=safe_message(v['last_agent_message'])
                    # 키·인증 정보는 이 수집 경로에 필요하지 않다. 감지하면 내용을 보관하지 않는다.
                    candidates.append({'kind':'agent_final','event_id':'final:'+sid+':'+str(v.get('turn_id')), 'timestamp':t,'parent_thread_id':self.parent,'thread_id':sid,'agent_path':path,'agent_role':role,'turn_id':v.get('turn_id'),'text':text,'secret_suspected':secret_suspected,'native_task_complete':True,'source_ref':ref})
            for call_id,(v,args,t,ref) in calls.items():
                if call_id not in outputs:continue
                result,finished,oref=outputs[call_id]
                try:out=json.loads(result.get('output','{}'))
                except ValueError:out={'message':str(result.get('output',''))[:200]}
                message=args.get('message');encrypted=isinstance(message,str) and message.startswith('gAAAA')
                safe_args={k:args[k] for k in ('agent_type','task_name','target','fork_turns') if k in args}
                safe_args['encrypted_message']=encrypted
                if isinstance(message,str) and not encrypted:
                    safe_args['message'],safe_args['secret_suspected']=safe_message(message)
                safe_out={k:out[k] for k in ('task_name','agent_id','message','status','timed_out','error') if k in out} if isinstance(out,dict) else {'value':str(out)[:200]}
                if 'message' in safe_out:safe_out['message'],safe_out['secret_suspected']=safe_message(safe_out['message'])
                success=not ('error' in safe_out or str(safe_out.get('status','')).lower() in ('failed','error'))
                candidates.append({'kind':'call_completed','event_id':'call:'+call_id,'timestamp':finished,'started_at':t,'parent_thread_id':self.parent,'sender_thread_id':sid,'sender_agent_path':path,'sender_role':role,'call_id':call_id,'namespace':'collaboration','name':v['name'],'arguments':safe_args,'output':safe_out,'call_output_observed':True,'success':success,'source_ref':ref,'output_source_ref':oref})
        # 같은 객체는 이번 감독기 프로세스가 처음 관측한 버전 그대로 유지한다.
        for event in sorted(candidates,key=lambda v:(epoch(v['timestamp']),v['event_id'])):
            if event['event_id'] in self.seen:continue
            event.update(captured_by='icaif-supervisor',capture_id=self.folder.name)
            self.records.append(event);self.seen.add(event['event_id'])
        # 실제 persisted source에서 생성한 메모리 원장을 다시 쓴다. agent의 파일 편집을 받아들이지 않는다.
        tmp=self.output.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in self.records));tmp.replace(self.output)
        return {'events':len(self.records),'agent_profiles':sum(x['kind']=='agent_metadata' and x['profile_loading_verified'] for x in self.records),'native_completed_replies':sum(x['kind']=='agent_final' for x in self.records)}
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--folder',required=True,type=Path);p.add_argument('--thread-id',required=True);p.add_argument('--since',required=True)
    a=p.parse_args();print(json.dumps(Telemetry(a.folder,a.root,a.thread_id,a.since).capture(),ensure_ascii=False))
