# ICAIF 2026 Trading Agent Competition

FINX Lab(한양대학교) 팀 soob finx의 ICAIF 2026 Trading Agent Competition 코드와 기록입니다.

## 데이터

원자료는 용량과 제공자 약관 때문에 이 저장소에 넣지 않았습니다. 학습·검증·대회 라운드 입력에 쓴 원자료는 Google Drive의 압축 파일 하나에 모아 두었습니다.

**다운로드:** [ICAIF2026_raw_data_20261126.zip](https://drive.google.com/file/d/1Xu886edC75MS_YBx5_xrpGTMR7J3F8vv/view?usp=drive_link) (68MB, 파일 488개)

압축을 풀면 아래 폴더가 나옵니다.

| zip 안 경로 | 내용 |
|---|---|
| `Documents/Codex/2026-10-08/.../work/DeepAries/data/dj30/` | 모델 학습용 DJ30 일봉 (`dj30_data.csv`, `dj30_general_data.csv`) |
| `Projects/ICAIF2026/data/raw/` | 대회 공식 시간봉 `hourly_market_data_2021_2026.parquet` |
| `Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007/` | 모의대회 기간(2026-09-17~10-07) Twelve Data 응답과 수집 스크립트 |
| `Documents/Codex/2026-10-08/.../work/twelve_mock/icaif2026_validation_raw_twelve/` | 검증용 Twelve Data 종목별 일봉 30개 |
| `Projects/ICAIF2026_recovery_20261031/preserved/runtime/agent/context/` | 2026-10-12 라운드 1 직전에 보존한 일봉·시간봉 입력 |
| `Documents/Codex/2026-10-27/.../fixtures/preflight/` | 같은 라운드의 재현용 입력 스냅샷(일봉·시간봉·종목별 분봉) |

Twelve Data 등 외부 제공자 자료는 각 제공자의 약관을 따릅니다. 자료별 출처와 다시 받는 방법은 [`New_tradingagent_2026/DATA_SOURCES.md`](New_tradingagent_2026/DATA_SOURCES.md)에 있습니다.
