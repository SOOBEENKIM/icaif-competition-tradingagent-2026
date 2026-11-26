ICAIF 2026 준비 자료 — 2026-10-02

이 폴더는 4way 워크스테이션 또는 로컬 중 한 곳에 작업 기준으로 둘 수 있습니다.
4way로 옮긴 뒤 VS Code Remote-SSH로 그 폴더를 열면 파일과 Python 실행은 원격에서 처리할 수 있습니다.
이 패키지를 만들었다는 사실은 dot의 4way 접근 권한이나 VPN 연결을 설정했다는 뜻이 아닙니다.
실제 4way로의 전송·환경 설치·등록·제출은 아직 하지 않았습니다.

포함된 자료:
- data/raw/hourly_market_data_2021_2026.parquet: 공식 dataset 1833 ZIP에서 꺼낸 원본. 수정하지 않았습니다.
- vendor/starter-kit/: 공식 GitHub의 검토 commit 원본.
- notebooks/01_inspect_market_data.ipynb: VS Code에서 실행할 데이터 점검 notebook. 설치 후 실행하세요.
- docs/: 상세 검토, 데이터 audit, 초기 dot 지침.
- manifest.json: 출처와 원본 해시.

원격 환경 준비 예시 (이 폴더를 작업 디렉터리로 한 뒤, Python 3.11 이상 권장):
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r vendor/starter-kit/requirements.txt pandas pyarrow ipykernel
python -m pip freeze > requirements.lock.txt

VS Code에서:
1. Remote-SSH: Connect to Host로 연구실 호스트에 접속합니다. VPN이 필요하면 먼저 연결합니다.
2. 이 폴더를 엽니다. 왼쪽 아래 SSH 호스트 표시를 확인합니다.
3. 원격 환경에 Microsoft Python/Jupyter 확장을 설치합니다.
4. notebooks/01_inspect_market_data.ipynb를 열고 .venv의 Python kernel을 선택합니다.
5. 처음 셀의 DATA 경로가 실제 4way의 원본 경로인지 확인한 후 실행합니다.

Parquet은 바이너리 표 형식입니다. 텍스트 편집기로 여는 것만으로 값이 보이지 않을 수 있습니다.
Notebook의 DataFrame 출력 또는 Data Viewer로 행과 열을 보세요.

bar 시각·가격 조정 정책:
- notebook은 실제 시각 분포, Parquet metadata, adj_close/close 관계, 누락·중복을 보여 줍니다.
- 이 결과만으로 bar 시각이 시작인지 종료인지, 가격 조정 원천 정책을 확정할 수 없습니다.
- 주최자 문서·출처 설명 또는 공식 답변을 근거로 확인해야 합니다.
- 확인 전에는 시간대 자동 변환, 임의로 모든 행에 1시간 더하기, 가격 보정으로 원본을 덮어쓰지 마세요.

등록 및 비밀:
팀 등록은 Codabench에서 별도 진행합니다. register.json은 4way에서 작성·검증할 수 있습니다.
실제 개인 platform token·team token은 .env 또는 지정된 비공개 위치에서 관리하고 공유 자료에 넣지 마세요.
현재 vendor의 credential 값은 공식 placeholder이며 실제 등록 정보가 아닙니다.

연결과 실행:
VS Code의 Remote-SSH, Codex 원격 프로젝트, dot의 컴퓨터 접근은 각각 별도 설정입니다.
dot에 연결한 컴퓨터를 통한 VPN/SSH 경로를 쓴다면 그 컴퓨터·앱·VPN이 사용 가능한 상태여야 합니다.
독립 실행기로 띄운 원격 Python 작업은 SSH 클라이언트와 분리해 운용할 수 있지만, dot이 자동으로 계속 접근할 수 있다는 보장은 아닙니다.
4way에서 Codabench·데이터 서비스에 접속할 수 있는지도 실제 환경에서 확인해야 합니다.
