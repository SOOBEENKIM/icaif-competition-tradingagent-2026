"""완료된 실행과 감사만 최종 계약으로 연결한다. 역할 최종화는 별도 단계다."""
from record_support import *

h=read(FOLDER/'hypothesis.json');snapshot=read(FOLDER/'preregistration-snapshot.json')
assert h==snapshot
records=read(FOLDER/'execution-records.json');paired=read(FOLDER/'paired-results.json');jobs=read(FOLDER/'job-results.json')['jobs'];post=read(FOLDER/'postflight.json')
assert len(records['actual_executions'])==6 and records['completed_and_audited']==6
assert post['original_guard_passed'] and not post['project_training_pids']
h['status']='executed';h['registration_stage']='등록6작업 실행·독립감사 완료; 예측·설정은 최초 사전등록과 동일'
write('hypothesis.json',h)
representative=next(e for e in records['actual_executions'] if e['job_id']==h['prediction']['representative_job'])
summary=next(j for j in jobs if j['job_id']==representative['job_id'])
i=read(FOLDER/'implementation.json');i.update(status='executed',hypothesis_sha256=sha(FOLDER/'hypothesis.json'),actual_execution=representative,actual_executions=records['actual_executions'],execution_stage='등록6작업 및 독립감사6개 완료',execution_records=ref(FOLDER/'execution-records.json'),preregistration_snapshot=ref(FOLDER/'preregistration-snapshot.json'))
write('implementation.json',i)
review=read(FOLDER/'review.json');review.update(status='executed',checks=[{'name':n,'status':'PASS','evidence':representative['audit']} for n in ('independent_accounting','period_alignment','metric_recalculation','input_cutoffs','preservation')],metrics={'period':'2024','evaluation_fee':.001,'unit':'fraction','values':{k:summary['metrics'][k] for k in KEYS}},all_job_results=ref(FOLDER/'job-results.json'),paired_comparison=ref(FOLDER/'paired-results.json'),unresolved_findings=['이번 실행 결과와 상태변경 후 새 가설SHA에 대한 세 역할의 사후 최종회신 대기'])
write('review.json',review)
all_pairs_good=all(p['all_four_nonworsening'] for p in paired['pairs']);improved=summary['equal31_pareto_improved']
if improved and all_pairs_good:verdict='accept';candidate='research_candidate'
else:verdict='hold';candidate='tradeoff_candidate'
primary=paired['primary_prediction_passed']
if not primary:verdict='reject'
reason=('등록CUDA6작업·동일40epoch·독립감사6개와 대응초기tensor 확인을 완료했다. '
       +('세시드 회전율 감소 예측은 충족했다. ' if primary else '세시드 모두 회전율이 증가하여 주예측을 반증했다. 첫seed는 수익·Sharpe·낙폭 개선과 회전율 악화가 상충하고 나머지 두seed는 네지표 모두 대조보다 악화됐다. ')
       +('모든 변경시드가equal31 대비 네지표 우위를 보였다. ' if paired['all_changed_seeds_pareto_equal31'] else '고정equal31 대비 모든 변경시드의 네지표 우위는 확인되지 않았다. ')
       +'상세 상충과 모든seed를 보존하고 종료후 근거 부족 대기를 요청한다. 사후 역할검토는 진행 중이다.')
d=read(FOLDER/'decision.json');d.update(status='executed',decided_at=now(),verdict=verdict,candidate_status=candidate,contract_hashes={n:sha(FOLDER/(n+'.json')) for n in ('hypothesis','implementation','review')},result_artifacts=paired['artifacts']+[ref(FOLDER/n) for n in ('execution-records.json','job-results.json','paired-results.json','postflight.json','preregistration-snapshot.json','pre-execution-agent-verification.json','evidence-review.json','literature-review.json','operational-observations.json')],next_action='이번 한 번 재개한 연구를 종료하고 근거 부족 대기로 복귀한다. 추가 새 근거 없이 같은 가설·기울기 설정·GPU 실험을 반복하거나 기존 후보를 교체하지 않는다.',original_guard={'manifest':post['manifest'],'before_passed':True,'after_passed':True},reason=reason,improved=improved,primary_prediction_passed=primary,new_training_jobs=6,new_test_evaluations=0,requested_supervisor_state='근거 부족 대기',supervisor_wait_applied=None,stagnation_count_at_start=8,stagnation_count_note='감독기가 시작 시 제공한8을 보존했다. 종료 후 실제 카운터와 대기 전환은 감독기 소유다.',limitations=h['limitations']+['감사PASS는실행·회계계약통과이며성능승리가아니다.','실제peer전달과암호화본문내용확인은별개다.'])
write('decision.json',d)
event('result_prepared','모든등록실행·감사를 완료하고 상태변경된 가설SHA로 사후 세역할 검토를 요청한다.',hypothesis=ref(FOLDER/'hypothesis.json'),results=ref(FOLDER/'paired-results.json'))
print(json.dumps({'hypothesis_sha256':sha(FOLDER/'hypothesis.json'),'primary_prediction_passed':primary,'improved':improved,'candidate_status':candidate},ensure_ascii=False))
