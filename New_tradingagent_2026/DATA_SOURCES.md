# data/ 재구축 안내

`data/` 폴더(약 4.7GB)는 이 저장소에 포함되어 있지 않습니다. 원본 서버 사본은 2026-11-26에 삭제되었습니다.
학습·검증·대회 라운드 입력용 원자료 묶음은 [Google Drive](https://drive.google.com/file/d/1Xu886edC75MS_YBx5_xrpGTMR7J3F8vv/view?usp=drive_link)에 있습니다(구성은 최상위 `README.md` 참고).
아래 출처와 스크립트로 다시 받을 수 있습니다. 각 외부 데이터셋의 원래 README는
`data/raw/external/<출처>/<리비전>/` 아래에 보존해 두었습니다.

자세한 수집 범위·검산 결과는 `README_KO.txt`, `reports/DATA_COLLECTION_KO.txt`, `reports/PREPROCESSING_KO.txt`를 참고하세요.

| 로컬 경로 | 출처 | 다시 받는 방법 | 비고 |
|---|---|---|---|
| `data/raw/official/hourly_data_2021_2026.zip`, `hourly_market_data_2021_2026.parquet` | 대회 공식 history data — https://hackathon2.deepintomlf.ai/datasets/1833/ | 공개 다운로드 https://hackathon2.deepintomlf.ai/datasets/download/id/1833/ | SHA256: ZIP `396a36e8…1652`, Parquet `d2d60204…6f2a` (전체 값은 `README_KO.txt`) |
| `data/raw/external/forecast_news/` → `data/processed/news_forecast/` | HF `shash42/forecast-news` @ `d0aac8c2f01c20f696806ef1f1c64af68bcdaff8` (Apache-2.0) | `scripts/collect_forecast_news.py` | 제목·URL 메타데이터만 수집 |
| `data/raw/external/finmultitime/` → `data/processed/news_finmultitime/` | HF `Wenyan0110/Multimodal-Dataset-Image_Text_Table_TimeSeries-for-Financial-Time-Series-Forecasting` @ `72d4e97b9acb92651949b8efb22c55676ff633ff` (MIT) | `scripts/collect_news_archive.py` → `scripts/normalize_finmultitime.py` | FinMultiTime, arXiv:2506.05019 |
| `data/raw/external/yahoo_drinkall/6d997eb7c829/` | Yahoo finance 뉴스 51,272건 (CC-BY-NC-SA-4.0), 코드: https://github.com/FelixDrinkall/when_dimensionality_hurts | 수동 다운로드 (HF 저장소 ID는 남은 코드에 기록되어 있지 않음, README 참고) | `.xz` 압축 → `xz -d` |
| `data/raw/external/alfonso_news/6440e2333bfa/news.parquet` | NAS-100 Financial News Sentiment (MIT) | 수동 다운로드 (HF 저장소 ID는 남은 코드에 기록되어 있지 않음, README 참고) | 2020-01-01~2025-12-31, 156,698건 |
| `data/raw/external/sec/` → `data/processed/sec/` | SEC EDGAR submissions / XBRL companyfacts | `scripts/collect_sec.py` | 2020~2026-10-12 공시 목록·XBRL 사실 |
| `data/raw/external/twelvedata/<snapshot>/` → `data/processed/twelvedata/` | Twelve Data `time_series` API | `scripts/collect_twelvedata.py` (환경변수 `TWELVEDATA_API_KEY` 필요) | 2021~2025 30분봉, 2026 1시간봉·30분봉 |
| `data/raw/external/yahoo_corporate_actions/20261012/` | Yahoo corporate actions | `scripts/build_competition_inputs.py` 참고 | |
| `data/raw/external/public_rss/20261012_v1/`, `publisher_times/20261012/` | 공개 RSS·발행사 페이지 | `scripts/collect_current_public_news.py`, `scripts/verify_news_times.py` | **시점 스냅샷이라 동일하게 재수집 불가** (2026-09-21~2026-10-12, 21건) |
| `data/processed/competition_v1/temporal.sqlite` | 위 자료들의 가공 결과 | `scripts/build_temporal_store.py`, `scripts/add_verified_news.py` | 원자료를 받은 뒤 재생성 |
