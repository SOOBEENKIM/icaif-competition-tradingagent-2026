"""별도 math.fsum 계산으로 훈련 IC 결과를 검산한다. 분석 스크립트는 호출하지 않는다."""
import argparse
import datetime
import hashlib
import io
import json
import math
import os
import re
import stat
from pathlib import Path

QUESTION = 'train_cross_sectional_signal_ic_and_stability'
METHOD = 'daily_cross_sectional_pearson_ic_year_blocks_v1'
INPUT = 'lab/trading-lab/research-inputs/train-only.npz'
MANIFEST = 'lab/trading-lab/research-inputs/train-only-manifest.json'
SOURCE_SHA = 'ac9a128660a03abb243b503134e67e302fa803d161c6b6bc247d87b89b366e49'
BASE = Path('lab/trading-lab/service/discovery/attempts')


def bytes_from_project(root, relative, maximum):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts: raise ValueError('입력 경로 오류')
    current = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW); opened = None
    try:
        for component in relative.parts[:-1]:
            descendant = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            os.close(current); current = descendant
        opened = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=current)
        info = os.fstat(opened)
        if not stat.S_ISREG(info.st_mode) or info.st_size > maximum: raise ValueError('파일 종류·크기 제한 오류')
        pieces = []; total = 0
        while total <= maximum:
            piece = os.read(opened, min(65536, maximum + 1 - total))
            if not piece: break
            pieces.append(piece); total += len(piece)
        if total > maximum: raise ValueError('파일 읽기 크기 제한 오류')
        return b''.join(pieces)
    finally:
        if opened is not None: os.close(opened)
        os.close(current)


def artifact_path(root, value):
    path = Path(value)
    if not path.is_absolute() or '..' in path.parts: raise ValueError('절대 artifact 경로 필요')
    relative = path.relative_to(root); fields = relative.relative_to(BASE).parts
    if len(fields) != 3 or fields[1] != 'artifacts' or not re.fullmatch('[A-Za-z0-9_-]{1,100}', fields[0]):
        raise ValueError('현재 탐색 artifact 경로만 허용한다.')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}\.json', fields[2]): raise ValueError('artifact 이름 오류')
    return relative, fields[0]


def save_report(root, relative, result):
    encoded = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW); descriptor = None
    try:
        for component in relative.parts[:-1]:
            try: os.mkdir(component, mode=0o755, dir_fd=directory)
            except FileExistsError: pass
            nextdir = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory); directory = nextdir
        descriptor = os.open(relative.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=directory)
        with os.fdopen(descriptor, 'wb') as f:
            descriptor = None; f.write(encoded); f.flush(); os.fsync(f.fileno())
        os.fsync(directory)
    finally:
        if descriptor is not None: os.close(descriptor)
        os.close(directory)
    return hashlib.sha256(encoded).hexdigest()


def plain_json(body):
    return json.loads(body, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('비유한 JSON')))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', required=True, type=Path)
    p.add_argument('--result', required=True); p.add_argument('--output', required=True)
    args = p.parse_args(); root = args.root.resolve()
    result_rel, attempt = artifact_path(root, args.result); output_rel, output_attempt = artifact_path(root, args.output)
    if attempt != output_attempt or result_rel == output_rel: raise ValueError('같은 탐색의 별도 감사 파일이어야 한다.')
    raw = bytes_from_project(root, INPUT, 16*1024*1024); manifest_bytes = bytes_from_project(root, MANIFEST, 65536)
    meta = plain_json(manifest_bytes); input_sha = hashlib.sha256(raw).hexdigest(); manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if not isinstance(meta, dict) or meta.get('schema_version') != 1 or meta.get('split') != 'train' or meta.get('dataset_sha256') != input_sha or meta.get('source_dataset_sha256') != SOURCE_SHA:
        raise ValueError('독립 감사의 훈련/원본 manifest SHA 계약 오류')
    if meta.get('rows') != 708 or meta.get('used_years') != [2021, 2022, 2023] or meta.get('closed_test_used') is not False:
        raise ValueError('독립 감사의708행·훈련 연도 계약 오류')
    features = meta.get('feature_names')
    if not isinstance(features, list) or len(features) != 18 or len(set(features)) != 18 or any(not isinstance(f, str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,100}', f) for f in features):
        raise ValueError('18개 고유 특징 이름 오류')
    import numpy as np
    with np.load(io.BytesIO(raw), allow_pickle=False) as container:
        if set(container.files) != {'X', 'returns', 'decision_time', 'target_end', 'source_end'}: raise ValueError('훈련 배열 whitelist 오류')
        data = {name: container[name] for name in container.files}
    x, y = data['X'], data['returns']
    if x.shape != (708, 30, 18) or y.shape != (708, 30) or x.dtype.kind != 'f' or y.dtype.kind != 'f' or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('독립 감사의 배열 형상·유한 실수 오류')
    clocks = {}
    for name in ('decision_time', 'target_end', 'source_end'):
        if data[name].shape != (708,) or data[name].dtype.kind != 'U': raise ValueError('독립 시각 배열 오류')
        clocks[name] = [datetime.datetime.fromisoformat(str(s).replace('Z', '+00:00')) for s in data[name]]
        if any(t.tzinfo is None for t in clocks[name]): raise ValueError('독립 시각 offset 누락')
    boundary = datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc)
    for before, decision, after in zip(clocks['source_end'], clocks['decision_time'], clocks['target_end']):
        if not before < decision < after < boundary: raise ValueError('독립 source/decision/target 경계 위반')
    if set(t.year for t in clocks['decision_time']) != {2021,2022,2023} or any(b <= a for a,b in zip(clocks['decision_time'],clocks['decision_time'][1:])):
        raise ValueError('독립 의사결정 순서·연도 오류')
    times = {f'max_{key}': max(value).isoformat() for key,value in clocks.items()}
    result_bytes = bytes_from_project(root, result_rel, 2*1024*1024); result = plain_json(result_bytes)
    result_sha = hashlib.sha256(result_bytes).hexdigest()
    inputs = [{'path':INPUT,'sha256':input_sha,'split':'train','closed_test_used':False}]
    if not isinstance(result,dict) or result.get('status') != 'PASS' or result.get('question_id') != QUESTION or result.get('method_id') != METHOD:
        raise ValueError('등록된 분석 결과 질문·방법 오류')
    for key, expected in {'split':'train','used_years':[2021,2022,2023],'input_artifacts':inputs,'input_manifest_sha256':manifest_sha,
                          'source_dataset_sha256':SOURCE_SHA,'training_split_verified':True,'closed_test_used':False,'gpu_training':False,
                          'model_fit':False,'policy_evaluation':False,'paid_api_krw':0,'test_evaluations':0,'samples':708,'assets':30,
                          'feature_names':features,'historical_point_in_time_certified':False,**times}.items():
        if result.get(key) != expected: raise ValueError('등록된 분석 결과 metadata 불일치: '+key)
    if result.get('decision_time') != [str(s) for s in data['decision_time']]: raise ValueError('결과 일별 순서 불일치')
    # NumPy 연산을 재사용하지 않고 각30종목의 합·곱을 math.fsum으로 재계산한다.
    rho = []
    for row in range(708):
        outcomes = [float(v) for v in y[row]]; average_y = math.fsum(outcomes)/30
        cy = [v-average_y for v in outcomes]; yy = math.fsum(v*v for v in cy); daily = []
        for column in range(18):
            values = [float(v) for v in x[row,:,column]]
            if min(values) == max(values) or min(outcomes) == max(outcomes): daily.append(None); continue
            average_x = math.fsum(values)/30; cx = [v-average_x for v in values]
            xx = math.fsum(v*v for v in cx)
            if xx <= 0 or yy <= 0: daily.append(None); continue
            daily.append(max(-1.,min(1.,math.fsum(a*b for a,b in zip(cx,cy))/math.sqrt(xx*yy))))
        rho.append(daily)
    metrics = {}
    for column, feature in enumerate(features):
        blocks = {}
        for year in ('2021','2022','2023','all'):
            indices = [i for i,t in enumerate(clocks['decision_time']) if year=='all' or t.year==int(year)]
            valid = [rho[i][column] for i in indices if rho[i][column] is not None]; count = len(valid)
            mean = math.fsum(valid)/count if count else 0.
            se = math.sqrt(math.fsum((v-mean)**2 for v in valid)/(count-1)/count) if count>1 else 0.
            blocks[year] = {'mean_ic':mean,'standard_error':se,'valid_days':count,'total_days':len(indices),
                            'mean_defined':int(count>0),'se_defined':int(count>1),
                            'positive_fraction':sum(v>0 for v in valid)/count if count else 0.,
                            'negative_fraction':sum(v<0 for v in valid)/count if count else 0.}
        positive = sum(blocks[str(yr)]['mean_ic']>0 for yr in (2021,2022,2023) if blocks[str(yr)]['mean_defined'])
        negative = sum(blocks[str(yr)]['mean_ic']<0 for yr in (2021,2022,2023) if blocks[str(yr)]['mean_defined'])
        nsign = positive+negative
        blocks['all'].update(nonzero_year_blocks=nsign,positive_year_blocks=positive,negative_year_blocks=negative,
                             year_mean_sign_agreement=max(positive,negative)/nsign if nsign else 0.,all_nonzero_years_same_sign=int(nsign>0 and not(positive and negative)))
        metrics[feature] = blocks
    flat = {f'{f}.{year}.{key}':v for f,blocks in metrics.items() for year,stats in blocks.items() for key,v in stats.items()}
    observed = result.get('daily_ic')
    if not isinstance(observed,list) or len(observed)!=708 or any(not isinstance(r,list) or len(r)!=18 for r in observed): raise ValueError('일별IC 형상 오류')
    max_error = 0.
    def compare(a,b):
        nonlocal max_error
        if a is None or b is None:
            if a is not None or b is not None: raise ValueError('미정의 IC 불일치')
            return
        if type(a) not in (int,float) or not math.isfinite(a): raise ValueError('감사 대상 숫자 오류')
        error=abs(a-b);max_error=max(max_error,error)
        if error>1e-10: raise ValueError('독립 IC 수치 오차 한도 초과')
    for arow,brow in zip(observed,rho):
        for a,b in zip(arow,brow):compare(a,b)
    recorded_flat = result.get('values')
    if not isinstance(recorded_flat,dict) or set(recorded_flat)!=set(flat): raise ValueError('분석 수치 key 불일치')
    if not isinstance(result.get('metrics'),dict) or set(result['metrics'])!=set(metrics): raise ValueError('분석 특징 key 불일치')
    for feature,blocks in metrics.items():
        if set(result['metrics'][feature])!=set(blocks): raise ValueError('분석 연도 key 불일치')
        for year,stats in blocks.items():
            if set(result['metrics'][feature][year])!=set(stats): raise ValueError('분석 통계 key 불일치')
            for key,value in stats.items():compare(result['metrics'][feature][year][key],value)
    for key,value in flat.items():compare(recorded_flat[key],value)
    # 감사 도중 원본·분석 결과가 바뀌었으면 보고서를 승인하지 않는다.
    if hashlib.sha256(bytes_from_project(root,INPUT,16*1024*1024)).hexdigest()!=input_sha or hashlib.sha256(bytes_from_project(root,MANIFEST,65536)).hexdigest()!=manifest_sha or hashlib.sha256(bytes_from_project(root,result_rel,2*1024*1024)).hexdigest()!=result_sha:
        raise ValueError('감사 중 입력 또는 분석 결과 변경')
    report = {'status':'PASS','checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'question_id':QUESTION,'method_id':METHOD,
              'result_sha256':result_sha,'input_artifacts':inputs,'input_manifest_sha256':manifest_sha,'source_dataset_sha256':SOURCE_SHA,
              'training_split_verified':True,**times,'split':'train','used_years':[2021,2022,2023],'closed_test_used':False,
              'gpu_training':False,'model_fit':False,'policy_evaluation':False,'paid_api_krw':0,'test_evaluations':0,
              'historical_point_in_time_certified':False,'max_abs_error':max_error,'checked_daily_feature_pairs':708*18,
              'verified_metrics':metrics,'verified_values':flat,'result_artifact':{'path':str(result_rel),'sha256':result_sha},
              'limitations':['math.fsum으로 원시 훈련 배열에서 다시 계산했다. 분석 함수와 계산 코드를 공유하지 않는다.',
                             '훈련 상관의 수치 검산이며 일반화·인과성·실제 거래 성과를 증명하지 않는다.',
                             '시각 경계는 바 표식에 대한 검사다. 당시 공개·수정 이력의 PIT 인증은 아니다.','표준오차는 시계열 의존성과 다중 비교를 보정하지 않았다.']}
    report_sha = save_report(root,output_rel,report)
    print(json.dumps({'status':'PASS','input_artifacts':inputs,'result_sha256':result_sha,
                      'output_artifact':{'path':str(output_rel),'sha256':report_sha},'max_abs_error':max_error,'paid_api_krw':0},ensure_ascii=False))


if __name__ == '__main__': main()
