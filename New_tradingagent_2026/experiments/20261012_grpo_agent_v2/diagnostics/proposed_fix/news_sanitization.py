"""독립된 종목 코드 토큰만 치환하는 후속 입력 수정안.

현재 동결된 실험 입력이나 코드에는 연결하지 않습니다.
회사명까지 제거하는 완전한 익명화 기능은 아닙니다.
"""
import re


def replace_ticker_tokens(title, symbols):
    alternatives = '|'.join(re.escape(s) for s in sorted(set(symbols), key=len, reverse=True))
    if not alternatives:
        return title
    return re.sub(r'(?<![A-Za-z0-9_])(?:' + alternatives + r')(?![A-Za-z0-9_])', '해당종목', title)


def regression_check():
    symbols = ['T', 'V', 'NVDA', 'JPM', 'CVX', 'AAPL']
    cases = [
        ('NVIDIA Tesla EV The JPMorgan', 'NVIDIA Tesla EV The JPMorgan'),
        ('NASDAQ:NVDA, NYSE:T, $V and AAPL.', 'NASDAQ:해당종목, NYSE:해당종목, $해당종목 and 해당종목.'),
        ('CVX gains versus XCVX and CVX2', '해당종목 gains versus XCVX and CVX2'),
        ('JPMorgan Chase (NYSE:JPM)', 'JPMorgan Chase (NYSE:해당종목)'),
        ('Is NVIDIA Corporation (NASDAQ:NVDA) Potentially Undervalued?',
         'Is NVIDIA Corporation (NASDAQ:해당종목) Potentially Undervalued?'),
    ]
    for actual, expected in cases:
        assert replace_ticker_tokens(actual, symbols) == expected
    return len(cases)


if __name__ == '__main__':
    print(f'실제 오류 제목을 포함한 {regression_check()}개 회귀 검사 통과. 동결 입력 변경 없음.')
