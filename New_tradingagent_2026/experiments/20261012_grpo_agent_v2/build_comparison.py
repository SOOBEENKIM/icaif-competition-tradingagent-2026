"""완료된 원장만 읽어 같은 기간의 대조군 비교를 저장합니다."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from data_pipeline import HERE, METRICS, save, sha


def compare(candidate, reference):
    directions = {'cumulative_return': 1, 'sharpe_ratio': 1,
                  'maximum_drawdown': -1, 'turnover': -1}
    deltas = {k: candidate[k] - reference[k] for k in METRICS}
    signed = [directions[k] * deltas[k] for k in METRICS]
    if all(x >= -1e-10 for x in signed) and any(x > 1e-10 for x in signed):
        verdict = '네 지표에서 열위 없이 개선'
    elif all(x <= 1e-10 for x in signed) and any(x < -1e-10 for x in signed):
        verdict = '대조군보다 열위'
    elif all(abs(x) <= 1e-10 for x in signed):
        verdict = '같은 성과'
    else:
        verdict = '지표 간 상충'
    return {'판정': verdict, 'candidate_minus_reference': deltas}


def main():
    rows = []
    by_period = {}
    for path in sorted((HERE / 'results').glob('*/*/summary.json')):
        row = json.loads(path.read_text())
        row['result_name'] = path.parent.name
        row['summary_sha256'] = sha(path)
        row['source_path'] = str(path)
        rows.append(row)
        by_period.setdefault(row['period'], {})[path.parent.name] = row
    comparisons = []
    for period, available in by_period.items():
        for name, candidate in available.items():
            if not name.startswith('seed'):
                continue
            references = ['untrained', 'cash', 'equal_buy_hold', 'momentum_buy_hold']
            if period == 'legacy_2026':
                references.append('legacy_candidate')
            for reference in references:
                if reference in available:
                    comparisons.append({'period': period, 'candidate': name,
                                        'reference': reference,
                                        **compare(candidate, available[reference])})
    report = {'as_of_utc': datetime.now(timezone.utc).isoformat(),
              'status': '예정된 36평가 완료' if len(rows) == 36 else '부분 결과',
              'completed_evaluations': len(rows), 'expected_evaluations': 36,
              'rows': rows, 'comparisons': comparisons,
              'scope': '2024 개발 평가와 이미 노출된 2026 진단 비교. 공식 점수·순위 또는 최종 미관측 시험 아님.',
              'selection': '추가 후보 선택·제출을 자동 실행하지 않음. 서로 다른 기간 결과의 직접 순위 비교 없음.'}
    save(HERE / 'comparison_results.json', report)
    with (HERE / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['기간', '조건', '단계', '수익률_pct', 'Sharpe',
                         '최대낙폭_pct', '평균라운드회전율_pct', '수수료_USD', '결과파일_SHA256'])
        for row in rows:
            stage = '거래 추가학습 완료' if row['result_name'].startswith('seed') else '대조군'
            writer.writerow([row['period'], row['result_name'], stage,
                             100 * row['cumulative_return'], row['sharpe_ratio'],
                             100 * row['maximum_drawdown'], 100 * row['turnover'],
                             row['total_fees'], row['summary_sha256']])
    print(json.dumps({'status': report['status'], 'completed_evaluations': len(rows),
                      'trained_comparisons': len(comparisons)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
