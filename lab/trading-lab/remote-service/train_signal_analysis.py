"""보호된 훈련 전용 배열의 종목간 IC를 CPU로 진단한다. 학습·정책평가는 없다."""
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
OUTPUT_BASE = Path('lab/trading-lab/service/discovery/attempts')
YEARS = (2021, 2022, 2023)
LIMITS = ['훈련 구간의 상관 진단이며 일반화·인과성·실제 거래 수익의 증거가 아니다.',
          '특징은 사후 완성된 공식 과거 자료에서 만들었다. source_end는 바의 시각 표식이며 당시 공개·수정 이력이 증명됐다는 뜻이 아니다.',
          '2024·2025 평가, 모델 적합, 정책 평가, GPU 및 외부 API를 사용하지 않았다.',
          '상수 특징 또는 상수 수익의 일별 IC는 null이다. mean_defined/se_defined=0의 숫자0은 자리값이다.',
          '표준오차는 일별 IC의 표본 표준편차/유효일수 제곱근이다. 시계열 의존성과 다중 비교를 보정하지 않았다.']


def read_relative(root, relative, limit):
    """root FD에서 모든 성분을 확인하여 symlink·FIFO·외부 경로를 거부한다."""
    parts = Path(relative).parts
    if Path(relative).is_absolute() or '..' in parts or not parts:
        raise ValueError('입력 상대 경로 오류')
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    fd = None
    try:
        for name in parts[:-1]:
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory); directory = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError('입력 일반 파일·크기 제한 위반')
        body = bytearray()
        while len(body) <= limit:
            part = os.read(fd, min(65536, limit + 1 - len(body)))
            if not part: break
            body.extend(part)
        if len(body) > limit: raise ValueError('입력 읽기 크기 제한 위반')
        return bytes(body)
    finally:
        if fd is not None: os.close(fd)
        os.close(directory)


def output_relative(root, value):
    path = Path(value)
    if not path.is_absolute() or '..' in path.parts: raise ValueError('출력은 절대 경로여야 한다.')
    rel = path.relative_to(root)
    parts = rel.relative_to(OUTPUT_BASE).parts
    if len(parts) != 3 or parts[1] != 'artifacts' or not re.fullmatch('[A-Za-z0-9_-]{1,100}', parts[0]):
        raise ValueError('현재 탐색 attempts/<id>/artifacts 출력만 허용한다.')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}\.json', parts[2]):
        raise ValueError('출력 JSON 파일 이름 오류')
    return rel


def write_new(root, rel, value):
    body = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    fd = None
    try:
        for name in rel.parts[:-1]:
            try: os.mkdir(name, mode=0o755, dir_fd=directory)
            except FileExistsError: pass
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory); directory = child
        fd = os.open(rel.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=directory)
        with os.fdopen(fd, 'wb') as stream:
            fd = None; stream.write(body); stream.flush(); os.fsync(stream.fileno())
        os.fsync(directory)
    finally:
        if fd is not None: os.close(fd)
        os.close(directory)
    return hashlib.sha256(body).hexdigest()


def load_train(root):
    import numpy as np
    raw = read_relative(root, INPUT, 16 * 1024 * 1024)
    meta_raw = read_relative(root, MANIFEST, 65536)
    manifest = json.loads(meta_raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('비유한 JSON')))
    input_sha = hashlib.sha256(raw).hexdigest()
    if not isinstance(manifest, dict) or manifest.get('schema_version') != 1 or manifest.get('split') != 'train':
        raise ValueError('훈련 추출 manifest 오류')
    if manifest.get('dataset_sha256') != input_sha or manifest.get('source_dataset_sha256') != SOURCE_SHA:
        raise ValueError('보호된 훈련/원본 배열 SHA 불일치')
    if manifest.get('rows') != 708 or manifest.get('used_years') != list(YEARS) or manifest.get('closed_test_used') is not False:
        raise ValueError('훈련 전용708행·연도 계약 오류')
    names = manifest.get('feature_names')
    if not isinstance(names, list) or len(names) != 18 or len(set(names)) != 18 or any(not isinstance(n, str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,100}', n) for n in names):
        raise ValueError('18개 고유 특징 이름 오류')
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        if set(archive.files) != {'X', 'returns', 'decision_time', 'target_end', 'source_end'}:
            raise ValueError('훈련 전용 다섯 배열만 허용한다.')
        arrays = {key: archive[key] for key in archive.files}
    x = arrays['X']; returns = arrays['returns']
    if x.shape != (708, 30, 18) or returns.shape != (708, 30) or x.dtype.kind != 'f' or returns.dtype.kind != 'f':
        raise ValueError('훈련 배열 형상·실수 dtype 오류')
    if not np.isfinite(x).all() or not np.isfinite(returns).all(): raise ValueError('비유한 훈련 값')
    clocks = {}
    for field in ('decision_time', 'target_end', 'source_end'):
        vector = arrays[field]
        if vector.shape != (708,) or vector.dtype.kind != 'U': raise ValueError('훈련 시각 배열 오류')
        parsed = [datetime.datetime.fromisoformat(str(s).replace('Z', '+00:00')) for s in vector]
        if any(t.tzinfo is None for t in parsed): raise ValueError('시각 UTC offset 누락')
        clocks[field] = parsed
    cutoff = datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc)
    decisions = clocks['decision_time']
    if any(not s < d < e < cutoff for s, d, e in zip(clocks['source_end'], decisions, clocks['target_end'])):
        raise ValueError('source_end<decision<target_end<2024 경계 위반')
    if any(b <= a for a, b in zip(decisions, decisions[1:])) or set(d.year for d in decisions) != set(YEARS):
        raise ValueError('훈련 의사결정 순서·연도 오류')
    times = {f'max_{key}': max(value).isoformat() for key, value in clocks.items()}
    return x.astype('float64'), returns.astype('float64'), names, arrays, decisions, input_sha, hashlib.sha256(meta_raw).hexdigest(), times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path); parser.add_argument('--output', required=True)
    args = parser.parse_args(); root = args.root.resolve(); out = output_relative(root, args.output)
    import numpy as np
    x, y, names, arrays, decisions, input_sha, manifest_sha, times = load_train(root)
    ycenter = y - y.mean(axis=1, keepdims=True)
    xcenter = x - x.mean(axis=1, keepdims=True)
    denominator = np.sqrt((xcenter*xcenter).sum(axis=1) * (ycenter*ycenter).sum(axis=1)[:, None])
    valid = (np.ptp(x, axis=1) > 0) & (np.ptp(y, axis=1)[:, None] > 0) & (denominator > 0)
    daily = np.full((708, 18), np.nan)
    np.divide((xcenter*ycenter[:, :, None]).sum(axis=1), denominator, out=daily, where=valid)
    daily = np.clip(daily, -1., 1.)
    years = np.array([d.year for d in decisions])
    metrics = {}
    for j, name in enumerate(names):
        blocks = {}
        for block in (*YEARS, 'all'):
            mask = np.ones(708, dtype=bool) if block == 'all' else years == block
            v = daily[mask, j]; finite = v[np.isfinite(v)]; n = len(finite)
            blocks[str(block)] = {'mean_ic': float(finite.mean()) if n else 0.,
                                 'standard_error': float(finite.std(ddof=1)/math.sqrt(n)) if n > 1 else 0.,
                                 'valid_days': n, 'total_days': int(mask.sum()), 'mean_defined': int(n > 0), 'se_defined': int(n > 1),
                                 'positive_fraction': float((finite > 0).mean()) if n else 0.,
                                 'negative_fraction': float((finite < 0).mean()) if n else 0.}
        signs = [np.sign(blocks[str(year)]['mean_ic']) for year in YEARS if blocks[str(year)]['mean_defined'] and blocks[str(year)]['mean_ic'] != 0]
        positive = sum(s > 0 for s in signs); negative = sum(s < 0 for s in signs)
        blocks['all'].update(nonzero_year_blocks=len(signs), positive_year_blocks=int(positive), negative_year_blocks=int(negative),
                             year_mean_sign_agreement=float(max(positive, negative)/len(signs)) if signs else 0.,
                             all_nonzero_years_same_sign=int(bool(signs) and not (positive and negative)))
        metrics[name] = blocks
    values = {f'{name}.{year}.{key}': value for name, blocks in metrics.items() for year, stats in blocks.items() for key, value in stats.items()}
    inputs = [{'path': INPUT, 'sha256': input_sha, 'split': 'train', 'closed_test_used': False}]
    result = {'status': 'PASS', 'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'question_id': QUESTION, 'method_id': METHOD,
              'split': 'train', 'used_years': list(YEARS), 'input_artifacts': inputs, 'input_manifest_sha256': manifest_sha,
              'source_dataset_sha256': SOURCE_SHA, 'training_split_verified': True, **times,
              'closed_test_used': False, 'gpu_training': False, 'model_fit': False, 'policy_evaluation': False, 'paid_api_krw': 0, 'test_evaluations': 0,
              'samples': 708, 'assets': 30, 'feature_names': names, 'decision_time': [str(s) for s in arrays['decision_time']],
              'daily_ic': [[float(v) if np.isfinite(v) else None for v in row] for row in daily], 'metrics': metrics, 'values': values,
              'historical_point_in_time_certified': False, 'limitations': LIMITS}
    if hashlib.sha256(read_relative(root, INPUT, 16*1024*1024)).hexdigest() != input_sha or hashlib.sha256(read_relative(root, MANIFEST, 65536)).hexdigest() != manifest_sha:
        raise ValueError('진단 중 보호 입력 또는 manifest 변경')
    output_sha = write_new(root, out, result)
    print(json.dumps({'status': 'PASS', 'input_artifacts': inputs, 'input_manifest_sha256': manifest_sha,
                      'output_artifact': {'path': str(out), 'sha256': output_sha}, 'paid_api_krw': 0}, ensure_ascii=False))


if __name__ == '__main__': main()
