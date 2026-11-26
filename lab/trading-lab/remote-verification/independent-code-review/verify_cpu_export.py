"""무학습 합성 CPU 모델로 export 지원 경계를 확인한다."""
from pathlib import Path
import sys,tempfile,json,hashlib,copy
ROOT=Path(__file__).resolve().parents[2]
RUNTIME=ROOT/'outputs/trading-lab/remote-runtime'
sys.path.insert(0,str(RUNTIME))
import torch
import train
import audit

class DifferentPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer=torch.nn.Linear(18,1)
        self.register_buffer('scale',torch.tensor(0.5))
        self.register_buffer('offset',torch.tensor(0.07),persistent=False)
        self.lifted=torch.tensor(0.01)
    def forward(self,x):
        s=self.layer(x).squeeze(-1)*self.scale+self.offset+self.lifted
        w=torch.softmax(torch.cat((s,x.mean((1,2))[:,None]),1),1)
        q=w[:,:30].clamp(max=.3)
        return torch.cat((q,1-q.sum(1,keepdim=True)),1)

def main():
    checks=[]
    with tempfile.TemporaryDirectory(prefix='icaif-export-review-') as tmp:
        job=Path(tmp);torch.manual_seed(22);model=DifferentPolicy().eval()
        payload={'state_dict':{k:v.detach().clone() for k,v in model.state_dict().items()}}
        x=torch.randn(2,30,18)
        train.save_cpu_export(model,x,1210,payload,job,torch)
        p=torch.export.load(job/'model_cpu.pt2')
        for n in (1,2,17,959,1210):
            a=torch.randn(n,30,18)
            with torch.no_grad():delta=float((p.module()(a)-model(a)).abs().max())
            assert delta==0
            checks.append({'name':f'동적 batch {n}','status':'PASS','max_delta':delta})
        assert set(p.state_dict)==set(model.state_dict())
        assert all(torch.equal(p.state_dict[k],v) for k,v in model.state_dict().items())
        assert set(p.constants)==set(payload['export_constants'])
        assert 'offset' in payload['model_buffers']
        specs={s.target:s.kind.name for s in p.graph_signature.input_specs}
        assert specs['offset']=='BUFFER' and specs['lifted']=='CONSTANT_TENSOR'
        checks.append({'name':'파라미터/영구·비영구 buffer/lifted tensor 연결','status':'PASS','input_kinds':specs})
        m,review=audit.load_cpu_graph(payload,job,torch,1210)
        with torch.no_grad():assert torch.equal(m(x),model(x))
        checks.append({'name':'고정 auditor의 다른 구조 그래프 로드/재실행','status':'PASS','mode':review['mode']})
        mutations={
            'parameter':lambda z:z['state_dict']['layer.weight'].add_(1),
            'nonpersistent_buffer':lambda z:z['model_buffers']['offset'].add_(1),
            'lifted_tensor':lambda z:z['export_constants']['lifted'].add_(1),
            'signature':lambda z:z['export_signature'].pop(),
            'graph_hash':lambda z:z.update(export_sha256='0'*64),
            'interface':lambda z:z['interface'].update(batch_max=1211),
            'torch_version':lambda z:z.update(export_torch_version='invalid'),
        }
        for label,mutate in mutations.items():
            changed=copy.deepcopy(payload);mutate(changed)
            try:audit.load_cpu_graph(changed,job,torch,1210)
            except (AssertionError,ValueError,KeyError):pass
            else:raise AssertionError('감사 변조 차단 실패: '+label)
            checks.append({'name':'고정 감사 변조 차단 '+label,'status':'PASS'})
        wrong={'state_dict':{k:v.detach().clone() for k,v in model.state_dict().items()}}
        wrong['state_dict']['layer.weight']+=1
        fail=job/'failure';fail.mkdir()
        try:train.save_cpu_export(model,x,1210,wrong,fail,torch)
        except train.ExportFailure:pass
        else:raise AssertionError('상태 변조를 허용했습니다.')
        assert json.loads((fail/'export-failure.json').read_text())['성과성공'] is False
        checks.append({'name':'그래프↔모델 파라미터 변조 차단','status':'PASS'})
        try:train.constant_manifest(object(),torch)
        except train.ExportFailure:pass
        else:raise AssertionError('사용자 정의 상수를 허용했습니다.')
        checks.append({'name':'지원하지 않는 상수 명시적 실패','status':'PASS'})
    result={'status':'PASS','scope':'합성 CPU 무학습; 실제 대회 학습/원격 GPU 실행 아님','checks':checks,'train_sha256':hashlib.sha256((RUNTIME/'train.py').read_bytes()).hexdigest(),'audit_sha256':hashlib.sha256((RUNTIME/'audit.py').read_bytes()).hexdigest(),'torch_version':str(torch.__version__)}
    (Path(__file__).parent/'cpu-export-independent-review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
