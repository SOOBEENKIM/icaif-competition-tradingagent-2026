# -*- coding: utf-8 -*-
"""이전된 원본과 새 실행 출력의 경로를 분리한다. 원본은 수정하지 않는다."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib,json,os,re

RUNTIME=Path(__file__).resolve().parent
RAW_SHA256='d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a'
ENGINE_SHA256='c266067797a8ffff1c3908d48f2eec14fa097f24f86d1629695d06be3ec30816'


def now():return datetime.now(timezone.utc).isoformat()
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def read_json(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return default

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(temp,path)

def identifier(value):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',value):raise ValueError('실행 이름에는 영문·숫자·밑줄·하이픈만 사용할 수 있습니다.')
    return value

class Settings:
    def __init__(self,project_root=None):
        root=project_root or os.environ.get('TRADING_PROJECT_ROOT')
        if not root:raise ValueError('TRADING_PROJECT_ROOT 또는 --project-root를 지정해야 합니다.')
        self.project=Path(root).expanduser().resolve()
        self.lab=Path(os.environ.get('TRADING_LAB_ROOT',str(self.project/'lab/trading-lab'))).resolve()
        self.source=Path(os.environ.get('TRADING_SOURCE_ROOT',str(self.project/'source/competition-chat-20261008/outputs/DeepAries_동반하락_추가개선_20261011'))).resolve()
        self.raw=Path(os.environ.get('TRADING_RAW_PATH',str(self.project/'source/ICAIF2026/data/raw/hourly_market_data_2021_2026.parquet'))).resolve()
        self.runs=Path(os.environ.get('TRADING_RUN_ROOT',str(self.project/'runs/remote'))).resolve()
        self.pilot=self.lab/'challenger-pilot'
        self.data=self.pilot/'data.npz';self.manifest=self.pilot/'data-manifest.json'
        self.cache=self.project/'work/remote-runtime/cache'
        allowed=(self.project/'runs').resolve()
        if self.runs!=allowed and allowed not in self.runs.parents:
            raise ValueError('새 출력 경로는 프로젝트 runs 하위에만 지정할 수 있습니다.')
        for archived in (self.lab,self.source,(self.project/'source').resolve(),(self.project/'external').resolve()):
            if self.runs==archived or archived in self.runs.parents:
                raise ValueError('새 출력 경로가 보존 자료 경로와 겹칩니다.')
    def job(self,run_id,job_id):
        path=(self.runs/identifier(run_id)/'workers'/identifier(job_id)).resolve()
        allowed=(self.project/'runs').resolve()
        if allowed not in path.parents:raise ValueError('최종 작업 경로가 프로젝트 runs 밖에 있습니다.')
        for archived in (self.lab,self.source,(self.project/'source').resolve(),(self.project/'external').resolve()):
            if path==archived or archived in path.parents:raise ValueError('최종 작업 경로가 보존 자료 내부입니다.')
        return path
    def describe(self):return {k:str(getattr(self,k)) for k in ('project','lab','source','raw','runs','pilot','data','manifest')}

def verify_snapshot(settings):
    """109개 원본 파일과 보존된 코드의 실제 해시를 읽기 전용으로 검사한다."""
    snapshot=read_json(RUNTIME/'origin-snapshot.json')
    if not snapshot:raise ValueError('원본 해시 스냅샷이 없습니다.')
    errors=[]
    for relative,expected in snapshot['files'].items():
        path=settings.project/relative
        if not path.is_file() or sha256(path)!=expected['sha256']:errors.append(relative)
    if errors:raise ValueError('원본 해시 불일치: '+', '.join(errors[:8]))
    return {'status':'PASS','checked_files':len(snapshot['files']),'snapshot_sha256':sha256(RUNTIME/'origin-snapshot.json'),'checked_at':now()}
