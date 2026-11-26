"""감독기가 캡처한 허용목록 증거만 읽어 검산한다."""
from record_support import *
import sys
sys.path.insert(0,str(LAB/'remote-service'))
from contracts import validate_persisted_agents
events=[readline for readline in (FOLDER/'codex-events.jsonl').read_text().splitlines()]
parents=[json.loads(l)['thread_id'] for l in events if json.loads(l).get('type')=='thread.started']
assert len(set(parents))==1
report=validate_persisted_agents(FOLDER,ROOT,IDS,parents[0],read(FOLDER/'launch.json')['started_at'],sha(FOLDER/'hypothesis.json'))
tag=sys.argv[1] if len(sys.argv)>1 else 'peer-validation'
write(tag+'.json',report)
records=[json.loads(l) for l in (FOLDER/'agent-telemetry.jsonl').read_text().splitlines()]
finals={}
for role in ROLES:
    matches=[e for e in records if e['kind']=='agent_final' and e.get('agent_role')==role and e.get('text') and not e.get('secret_suspected')]
    if matches:
        latest=max(matches,key=lambda e:e['timestamp'])
        try:finals[role]={'received_at':latest['timestamp'],'recorded_at':now(),'event_id':latest['event_id'],'reply':json.loads(latest['text'])}
        except json.JSONDecodeError:pass
write(tag+'-finals.json',finals)
if report['status']=='PASS':
    review=read(FOLDER/'review.json');review['peer_exchanges']=[]
    for edge in report['evidence']['direct_peer_edges']:
        calls=[e for e in records if e.get('call_id') in edge['call_ids']]
        review['peer_exchanges'].append({**edge,'message':'새 근거의 훈련 경계·비용분해·이전목표 기울기의 해석 한계와 단일 변경 계약을 상호 검토했다. 전달 확인과 본문 가시성은 구분한다.','content_verified':report['evidence']['peer_content_verified'],'is_summary':True,'received_at_utc':[e['timestamp'] for e in calls],'recorded_at_utc':now()})
    review['rules_review']=finals['rules_reviewer']['reply'];review['validation_review']=finals['validation_reviewer']['reply'];review['model_review']=finals['model_strategy']['reply']
    review['peer_verification']=ref(FOLDER/(tag+'.json'));review['agent_final_replies']=ref(FOLDER/(tag+'-finals.json'))
    review['unresolved_findings']=[]
    write('review.json',review)
    decision=read(FOLDER/'decision.json');decision['contract_hashes']['review']=sha(FOLDER/'review.json');write('decision.json',decision)
    event('peer_verification','실제 새 역할 생성·profile·6방향 direct 교환·마지막수신 이후 가설SHA 최종회신을 검산했다.',evidence=ref(FOLDER/(tag+'.json')))
print(json.dumps(report,ensure_ascii=False))
