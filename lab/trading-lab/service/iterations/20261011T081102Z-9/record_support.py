"""이번 부모의 기록 보조. 학습이나 감독기 변경 기능은 없다."""
from pathlib import Path
import datetime, hashlib, json, os, fcntl

FOLDER=Path(__file__).resolve().parent
LAB=FOLDER.parents[2]
ROOT=LAB.parents[1]
ROLES=('model_strategy','rules_reviewer','validation_reviewer')
IDS={r:'/root/'+r for r in ROLES}
KEYS=('cumulative_return','sharpe_ratio','maximum_drawdown','turnover')

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def ref(p):
    p=Path(p).resolve();return {'path':str(p),'sha256':sha(p)}
def write(name,value):
    p=FOLDER/name;t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    t.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def append(name,value):
    with (LAB/'service'/name).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def event(kind,message,**details):
    append('events.jsonl',{'type':kind,'iteration_id':FOLDER.name,'recorded_at':now(),'summary':message,'is_summary':True,**details})

def prepare_evidence():
    release=read(FOLDER/'evidence-release.json');links=[]
    for a in release['artifacts']:
        p=ROOT/a['path'];actual=ref(p)
        if actual['sha256']!=a['sha256']:raise ValueError('배포 근거 SHA 불일치')
        links.append(actual)
    publication=read(ROOT/release['artifacts'][3]['path'])
    manifest_entries=publication.get('artifacts',publication.get('files',[]))
    # 배포 문서의 연결목록 필드가 다르면 임의로 성공을 주장하지 않는다.
    if not isinstance(manifest_entries,list):raise ValueError('배포 원본 목록 형식 확인 필요')
    originals=[]
    for a in manifest_entries:
        p=ROOT/a['path'];actual=ref(p)
        if actual['sha256']!=a['sha256']:raise ValueError('배포 원본 SHA 불일치')
        originals.append(actual)
    previous=LAB/'service/iterations/20261011T074749Z-8'
    cost=read(ROOT/release['artifacts'][0]['path']);gradient=read(ROOT/release['artifacts'][1]['path'])
    diagnosis=[]
    for model in cost['models']:
        if model['state_mode']!='real' or model['state_scale']!=1:continue
        job=model['job_id'];worker=ROOT/'runs/remote/20261011T074749Z-8/workers'/job
        result=read(worker/'results.json');ledger=read(worker/'ledger.json')
        cash=[r['cash']/(r['nav_before']-r['fee']) for r in ledger]
        changes=[sum(abs(a-b) for a,b in zip(ledger[i]['target_weights'],ledger[i-1]['target_weights'])) for i in range(1,len(ledger))]
        diagnosis.append({'job_id':job,'seed':model['seed'],'metrics':result['results'][0]['validation'],'fees_usd':sum(r['fee'] for r in ledger),'mean_cash_fraction_after_execution':sum(cash)/len(cash),'mean_target_stock_l1_change':sum(changes)/len(changes),'actions':{a:sum(r['action']==a for r in ledger) for a in sorted({r['action'] for r in ledger})},'execution_price_substituted_count':sum(bool(r['execution_price_substituted']) for r in ledger),'fee_surrogate_minus_exact':model['summary']['fee_surrogate_minus_exact'],'results':ref(worker/'results.json'),'ledger':ref(worker/'ledger.json')})
    baseline=LAB/'remote-verification/cuda-graph-environment/workers/wider_policy_seed_20261010'
    write('evidence-review.json',{'iteration_id':FOLDER.name,'observed_at':now(),'release':ref(FOLDER/'evidence-release.json'),'release_reason':release['reason'],'release_is_authorization':False,'released_artifacts':links,'publication_originals':originals,'publication_original_count':len(originals),'training_rows':cost['training_rows'],'training_source_max':cost['max_source_end'],'training_label_max':cost['max_target_end'],'training_decision_max':cost['max_decision_time'],'prior_decision':ref(previous/'decision.json'),'prior_pairs':ref(previous/'paired-results.json'),'initial_source_artifacts':[ref(baseline/(n+'.json')) for n in ('results','independent-audit','ledger','surrogate_discrepancy','architecture-lineage')],'prior_development_diagnosis':diagnosis,'finding':'수치 비용근사의 오차는 작아 주요 원인 근거가 약하다. 같은 훈련 출력의 이전 목표 경로를 끊으면 출력 기울기가 약9.4% 바뀐다는 새 기작 근거를 단일 통제 비교로 검토한다.','limitations':['출력 leaf gradient이며 parameter 업데이트·성과 개선 증거가 아니다.','기존 기울기가 오류라는 결론은 지원되지 않는다.','2024에서 선택한 모델의 과거 train708 진단이며 새 독립 표본이 아니다.','원자료 전체 컨테이너의 추출·해시 바이트 접근과2025새 분석·평가0을 구분한다.','bar 시각·당시 이용 가능성과 수정판 정보의 한계는 기존 계약에 남는다.'],'new_test_evaluations':0,'paid_api_krw':0})
    write('literature-review.json',{'iteration_id':FOLDER.name,'observed_at':now(),'sources':[{'url':'https://papers.nips.cc/paper_files/paper/1998/file/4e6cd95227cb0c280e99a195be5f6615-Paper.pdf','title':'Reinforcement Learning for Trading','authors':'John Moody, Matthew Saffell','location':'Eq.6~7','finding':'거래비용이 있는 정책의 기울기에 현재와 이전 action의 미분 경로가 함께 나타난다. 기존 이전목표 경로를 버그로 단정할 수 없다는 반론이다.'},{'url':'https://docs.pytorch.org/docs/2.14/generated/torch.Tensor.detach.html','title':'torch.Tensor.detach','finding':'계산 그래프에서 분리한 tensor를 반환하며 원 tensor와 storage를 공유한다. 구현에서 제자리 값을 수정하지 않고 경로만 끊는다.'}],'interpretation':'detach는 의도적으로 제한한 기울기라는 모델링 선택이다. 문헌만으로 회전율 감소나 성능 우위를 예측 확정하지 않는다.','new_market_data':False})
    event('evidence_review','새 배포 근거와 이전 상충 결과·훈련 경계를 확인하고 기울기 경로의 단일 비교를 준비했다.',evidence=ref(FOLDER/'evidence-review.json'))

if __name__=='__main__':prepare_evidence()
