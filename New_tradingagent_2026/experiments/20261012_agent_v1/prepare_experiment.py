"""실행 전 계약·보존 해시·계좌 검사를 기록합니다."""
import json
import subprocess
from datetime import datetime, timezone
import numpy as np
from experiment_core import *

def main():
    if (HERE/'preregistration.json').exists():
        raise SystemExit('사전등록 파일은 덮어쓰지 않습니다.')
    data = Data()
    full = data.schedule('training')
    # 각 월의 첫 거래일과 16일 이후 첫 거래일 두 관측, 두 번째 라운드.
    chosen = []
    for year in range(2021, 2024):
        for month in range(1, 13):
            for first in (1, 16):
                candidates = [r for r in full if r['session'][:7] == f'{year}-{month:02d}' and
                              first <= int(r['session'][-2:]) < (16 if first == 1 else 32) and r['number']==2]
                for r in candidates:
                    row = data.row(r['round_id'])
                    if row.return_65bars.notna().all() and not row.price_stale.any():
                        j = next(i for i, x in enumerate(full) if x['round_id'] == r['round_id'])
                        future = full[j+1:j+8]
                        if len(future)==7 and future[-1]['session'][:4] == str(year):
                            chosen.append({'round': r, 'future': future, 'initial_state': len(chosen)%3})
                        break
    assert len(chosen) >= 65
    save(HERE/'training_observations.json', chosen)
    files = [OLD_RESULT/'ledger.json', OLD_RESULT/'summary.json', OLD_RESULT/'metrics_input.json',
             PRICE_PANEL/'exactexecutionpanel.jsonl', PRICE_PANEL/'sessionclosepanel.jsonl', PRICE_ROOT/'round_schedule.jsonl']
    files += [p for p in OLD.rglob('*') if p.is_file() and p.suffix in {'.py', '.pt', '.joblib'}]
    files += list((ROOT/'starter-kit').rglob('*.py'))
    files += [STORE/n for n in ['round_features.parquet', 'rounds.parquet', 'bars_30min.parquet', 'temporal.sqlite']]
    protected = {str(p): sha(p) for p in files}
    save(HERE/'preservation_before.json', protected)
    contract = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'authorization': '2026-10-12 사용자가 새 가상환경 설치, 실제 CUDA 연산, 논문 기반 대회 적응 실행과 기존 대비 결과 비교를 명시 요청함',
        'scope': '새 폴더의 유한한 첫 비교. 과거 자동 서비스와 후보는 보존. 공식 제출·주문·유료 API 호출 없음',
        'model': json.loads((HERE/'model_source.json').read_text()),
        'arms': {'A': '동결 Qwen3-4B, 실제 도구 선택, 고정 프롬프트',
                 'B': '같은 백본의 배분 선택 LoRA 강화학습, 도구 선택은 동결. 원논문 전체 GRPO 재현 아님',
                 'C': 'A와 같은 동결 백본, 완료된 과거 피드백으로 5거래일마다 정책 문장 갱신'},
        'action_space': ACTION_NAMES, 'tool_space': TOOL_NAMES,
        'training': {'years': [2021, 2022, 2023], 'observations': len(chosen), 'epochs': 1,
                     'seeds': [17, 29, 43], 'lora_rank': 8, 'lora_alpha': 16, 'lora_targets': ['q_proj', 'v_proj'],
                     'learning_rate': 2e-5, 'kl_coefficient': .02,
                     'reward': '7라운드 보유의 수수료 차감 로그수익 - 0.5×경로 최대낙폭 - 0.0005×초기 거래회전율. 6행동 보상 표준화 후 정책의 기대 보상 최대화',
                     'limitation': '희소한 월 2관측의 작은 적응 실험. 장기간 연속 계좌 GRPO·뉴스 도구 선택 강화학습을 완료했다고 주장하지 않음'},
        'evaluation': {'development': '2024-09-17~2024-10-07, 105라운드',
                       'comparison': '2026-09-17~2026-10-07, 기존과 같은 체결가·종가·취소 라운드의 104라운드',
                       'closed_2025': '평가하지 않음', 'legacy_exposure': '이미 본 2026 개발 비교이며 새 미관측 일반화 검증 아님',
                       'selection': '세 시드 모두 보고. 2026 비교를 보고 프롬프트·시드·checkpoint를 재선택하지 않음'},
        'budget': {'paid_api_krw': 0, 'max_gpu_workers': 4, 'job_seconds': 600, 'max_context_tokens': 4096,
                   'training_jobs': 3, 'adaptive_search': False},
        'limits': ['현재 LLM의 사전학습에 과거 시장 사건이 포함될 수 있음',
                   '뉴스 시각은 수집·출처 근거이며 모든 원문의 과거 불변성 인증이 아님',
                   '외부 제공자 가격이며 주최 원장 일치 미인증', '뉴스 결측 유지',
                   '2024 비교는 15거래일 초기 진단이며 연간 성능 주장이 아님'],
        'source_commit': subprocess.check_output(['git', '-C', str(ROOT/'vendor/AlphaQuanter'), 'rev-parse', 'HEAD'], text=True).strip(),
        'code_sha256': {p.name: sha(p) for p in HERE.glob('*.py')},
    }
    save(HERE/'preregistration.json', contract)
    checks = []
    w = np.ones(30)/30
    cash, q, gross, fee = fill(1e6, np.zeros(30), np.ones(30)*100, w)
    assert abs(q.sum()*100-1e6/1.001)<1e-7 and abs(fee-1e6/1.001*.001)<1e-7
    checks.append('최초 매수 비용의 폐형식 검산')
    c2, q2, n2, f2 = fill(cash, q, np.ones(30)*100, np.zeros(30))
    assert abs(c2 - (cash+q.sum()*100*.999))<1e-7 and not q2.any()
    checks.append('전량 매도 비용의 폐형식 검산')
    try:
        fill(1e6, np.zeros(30), np.ones(30), np.array([.4]+[0.]*29))
        raise AssertionError('상한 위반을 통과함')
    except ValueError:
        checks.append('종목 30% 상한 검사')
    for period in ['development_2024', 'legacy_2026']:
        schedule = data.schedule(period)
        for arm in ['cash', 'equal_buy_hold', 'momentum_buy_hold']:
            def decide(r, cash, shares, ledger):
                if ledger or arm == 'cash':
                    return None, {'basis': '고정 비교 기준'}
                row = data.row(r['round_id'])
                return data.candidates(row)[1 if arm=='equal_buy_hold' else 2], {'basis': '고정 비교 기준'}
            result = replay(schedule, decide)
            save_replay(HERE/'results'/period/arm, result)
        checks.append(period+' 계좌·평가 연결')
    # 보존된 기존 행동을 동일 가격으로 재실행해 같은 결과인지 확인합니다.
    old_ledger = {x['round_id']: x for x in json.loads((OLD_RESULT/'ledger.json').read_text())}
    def legacy(r, cash, shares, ledger):
        x = old_ledger[r['legacy_id']]
        return (None if x['action']=='HOLD' else np.array([x['weights'][s] for s in SYMBOLS])), {'basis': '동결된 기존 행동 재실행'}
    result = replay(data.schedule('legacy_2026'), legacy)
    original = json.loads((OLD_RESULT/'summary.json').read_text())
    differences = {k: result['summary'][k]-original[k] for k in METRICS}
    assert max(abs(x) for x in differences.values()) < 1e-8, differences
    save_replay(HERE/'results/legacy_2026/legacy_candidate', result)
    checks.append('기존 후보 네 지표 재현')
    save(HERE/'preflight.json', {'status': '통과', 'checks': checks, 'legacy_metric_deltas': differences})
    print(json.dumps({'status': '사전등록·기준선·기존 후보 재현 완료', 'training_observations': len(chosen), 'legacy_metric_deltas': differences}, ensure_ascii=False))

if __name__ == '__main__':
    main()
