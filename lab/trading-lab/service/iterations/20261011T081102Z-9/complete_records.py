"""사후 실제 역할 회신 검증 이후 부모 판정과 원장을 최종화한다."""
from record_support import *
import sys
sys.path.insert(0,str(LAB/'remote-service'))
from contracts import validate_cycle

peer=read(FOLDER/'peer-validation.json')
assert peer['status']=='PASS'
replies=read(FOLDER/'peer-validation-finals.json')
for r in ROLES:
    assert replies[r]['reply']['reviewed_hypothesis_sha256']==sha(FOLDER/'hypothesis.json')
    assert replies[r]['reply']['cycle_id']==FOLDER.name
review=read(FOLDER/'review.json')
review['unresolved_findings']=[]
review['limitations']=['교환도구·대상·시각·완료는검증했으나암호화본문내용검증은false다.','모든성과는2024개발진단이며일반화나공식점수를뜻하지않는다.','독립감사는같은13개산출물의계좌·시간·export·scaler·40epoch를검산한다. 훈련목적의경제인과는검증하지않는다.']
review['actual_verification']={k:peer['evidence'][k] for k in ('actual_delegation_verified','actual_replies_verified','actual_peer_exchange_verified','profile_loading_verified','peer_content_verified','peer_content_visibility','current_cycle_reply_bound')}
write('review.json',review)
d=read(FOLDER/'decision.json')
d.update(decided_at=now(),contract_hashes={n:sha(FOLDER/(n+'.json')) for n in ('hypothesis','implementation','review')},reason='등록CUDA6작업·동일40epoch·독립감사6개 및 대응초기tensor 검증을 완료했다. 세시드 모두 회전율이 증가해 주가설을 기각한다. 첫seed의 다른3지표개선과 회전율악화는 상충이며 나머지2seed는 네지표모두대조보다악화했다. equal31대비회전율도모두열세여서improved=false다. 새세역할의사후직접교환·최신가설SHA최종회신검증을통과했고추가새근거없으면대기로복귀한다.',peer_verified=True,peer_content_verified=False)
d['result_artifacts'] += [ref(FOLDER/n) for n in ('peer-validation.json','peer-validation-finals.json')]
write('decision.json',d)
audit=validate_cycle(FOLDER,ROOT);write('contract-check.json',audit)
if audit['status']!='PASS':
    print(json.dumps({'status':audit['status'],'errors':audit.get('errors'),'evidence':audit.get('evidence')},ensure_ascii=False));raise SystemExit(1)
marker=FOLDER/'final-ledger-written.json'
if not marker.exists():
    for e in review['peer_exchanges']:
        event('peer_exchange_summary',e['message'],from_role=e['from_role'],to_role=e['to_role'],from_agent=IDS[e['from_role']],to_agent=IDS[e['to_role']],call_ids=e['call_ids'],received_at_utc=e['received_at_utc'],content_verified=e['content_verified'])
    append('results.jsonl',{'type':'parent_cycle_decision','iteration_id':FOLDER.name,'recorded_at':now(),'status':'executed','contract_status':'PASS','verdict':d['verdict'],'candidate_status':d['candidate_status'],'improved':False,'primary_prediction_passed':False,'new_training_jobs':6,'completed_independent_audits':6,'test_evaluations':0,'selection_used_test':False,'paid_api_krw':0,'stagnation_count_at_start':8,'requested_supervisor_state':'근거 부족 대기','supervisor_wait_applied':None,'decision':ref(FOLDER/'decision.json'),'contract_check':ref(FOLDER/'contract-check.json'),'paired_results':ref(FOLDER/'paired-results.json'),'actual_peer_verified':True,'peer_content_verified':False,'reason':d['reason']})
    event('cycle_finalized','6작업·6감사·실제사후peer검증·네파일계약PASS. 주가설기각·상충기록·improved=false·근거부족대기요청.',decision=ref(FOLDER/'decision.json'),contract_check=ref(FOLDER/'contract-check.json'))
    write('final-ledger-written.json',{'recorded_at':now(),'decision_sha256':sha(FOLDER/'decision.json')})
print(json.dumps({'status':audit['status'],'errors':audit['errors'],'verdict':d['verdict'],'candidate_status':d['candidate_status'],'improved':d['improved'],'requested_supervisor_state':d['requested_supervisor_state'],'contract_hashes':d['contract_hashes']},ensure_ascii=False))
