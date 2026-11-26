CUDA 원격 실행본

이 폴더는 이전된 원본을 읽고 새로운 출력만 별도 경로에 씁니다. 원래 MPS 실험109파일과 보존코드4개는 origin-snapshot.json의 해시로 검사합니다. 원본 train_challenger.py·builder.py·model·NPZ·기존 결과를 수정하지 않습니다. 원본 common_daily_replay.py를 같은 해시로 복사하여 정확한 .001 매수·매도 회계를 유지합니다.

확인된 대상은 finx_sbk@166.104.16.108, Ubuntu20.04 x86_64, RTX3090 24GB 네 장입니다. root가 원격 설치와 실행을 담당합니다. 이 문서를 작성한 agent는 원격 학습을 실행하지 않았습니다.

경로
TRADING_PROJECT_ROOT=/home/ssd-990/soobeenkim/icaif_competition_tradingagent_2026
기본 자료: source/ICAIF2026/data/raw/hourly_market_data_2021_2026.parquet
원본 후보: source/competition-chat-20261008/outputs/DeepAries_동반하락_추가개선_20261011
원본 pilot 및 화면: lab/trading-lab/challenger-pilot, lab/trading-lab
새 출력: runs/remote/<run-id>/workers/<job-id>
실행 코드: lab/trading-lab/remote-runtime
원래 metadata 안의 Mac경로 문자열은 역사적 증거로 보존합니다. 실제 raw 경로는 설정으로 읽고 원래 SHA256을 직접 확인합니다. Mac의 .venv와 dylib을 실행에 사용하지 않습니다. root가 확인한 Linux Python·PyTorch CUDA·NumPy·pandas·scikit-learn·joblib·parquet·timezone 라이브러리가 필요합니다.

첫 한 GPU 작업
아래 PYTHON은 root가 실제 CUDA 지원을 확인한 원격 Python 경로로 바꿉니다. --check-only는 자료와 원본해시만 검사하며 GPU학습을 하지 않습니다. fit은 CPU/GPU forward·출력층 gradient 검증 후 한 seed를 최대40epoch·600초 학습합니다. 검증2024만으로 선택·평가하며 자동 반복에서는2025 변환·신경망 추론·평가를 하지 않습니다. --evaluation-split validation이 기본값입니다. 현재 실행본은 --evaluation-split test를 명시적으로 차단합니다. 새 시험은 중앙 노출 원장·신뢰된 운영 승인·이미 동결된 checkpoint를 읽는 별도 평가기가 필요합니다.

cd /home/ssd-990/soobeenkim/icaif_competition_tradingagent_2026
export TRADING_PROJECT_ROOT=/home/ssd-990/soobeenkim/icaif_competition_tradingagent_2026
CUDA_VISIBLE_DEVICES=0 PYTHON lab/trading-lab/remote-runtime/train.py --run-id cuda_environment_v1 --job-id seed_20261010 --seed 20261010 --penalty 0.001 --evaluation-split validation --device cuda:0 --mode fit --max-epochs 40 --max-seconds 600 --check-only
PYTHON lab/trading-lab/remote-runtime/launch_job.py --run-id cuda_environment_v1 --job-id seed_20261010 --seed 20261010 --penalty 0.001 --gpu 0 --mode fit --max-epochs 40 --max-seconds 600
PYTHON lab/trading-lab/remote-runtime/audit.py --run-id cuda_environment_v1 --job-id seed_20261010

GPU kernel검증만 먼저 하려면 wrapper에 --mode smoke와 별도 job-id를 씁니다. 이미 만들어진 job-id는 재사용하지 않습니다. CUDA가 불가능하면 실패를 남기며 CPU로 자동학습하지 않습니다. device-smoke.json에 실제GPU·CPU/GPU출력·마지막gradient 차이가 기록됩니다.

새 자료 구축
기존 공식raw-only data.npz를 그대로 사용하면 builder를 다시 실행할 필요가 없습니다. 새 배열을 구축하는 경우에만 builder.py --build-id 새이름으로 runs/remote/data-builds에 씁니다. 기존 pilot 자료를 덮어쓰지 않습니다. builder는 동일 원본·동일18개 전일 특징·원래 다음session09:30목표·연말target-end purge를 적용합니다.

여러 GPU 준비
PYTHON lab/trading-lab/remote-runtime/create_queue.py --run-id cuda_three_seed_v1 --gpus 0,1,2,3
이 명령은 비용계수.001/0 ×3seed의 여섯 작업을 등록할 뿐 학습을 시작하지 않습니다. root controller가 같은 물리GPU의 작업을 동시에 실행하지 않도록 제한하고 총round 예산을 정해야 합니다. 각worker는 자신만의 progress.json과 results.json을 씁니다. collector는 이 파일들을 읽어 remote_jobs와 실제 최신작업을 보여줍니다. 전체앙상블은 세seed 모두 완료·독립검산된 후에만 만들며 test기준 bestseed 선택을 금지합니다.

화면
PYTHON lab/trading-lab/remote-runtime/server.py --port 8765
server는127.0.0.1에만 열립니다. root가 SSH터널 또는 원격 Codex browser로 연결해야 합니다. 원본파일·token·credential을 제공하는 다운로드 경로는 없습니다. trace_reader는 이전된 검증 루트만 허용하고 official rounds/trace.json만 투영합니다. 원래 MPS 실험은 MPS 역사값으로 계속 표시합니다.

해석
2025는 이미 본 일별 진단입니다. 7라운드 기존후보6.020%와 직접 비교하지 않습니다. 원논문157개 월별 기업특성의 재현이 아닌 공식OHLCV 작은 적응 모델입니다. 이전수수료에 따른 실제보유차이를 무시하는 훈련비용근사와 exact계좌의 차이는 기록합니다. 새CUDA훈련은 하드웨어가 바뀐 새실행이며 기존6.41초와 동일결과/속도를 보장하지 않습니다. 현재후보 자동교체·공식제출·외부시장/모델API 호출은 구현하지 않습니다.

자동 연구 화면은 이 폴더의 index.html 복사본을 제공합니다. collector는 service/state.json·results.jsonl·iterations별 실제 hypothesis/review/decision과 worker별progress/audit를 읽습니다. Linux /proc에서 train.py/service.py PID를 확인한 경우에만 실행 확인으로 표시하며 PID가 없거나 재사용되면 실행을 추정하지 않습니다. 화면을 만든 사실은 서비스 시작이나 GPU학습 실행을 뜻하지 않습니다.

GPU 잠금은 CUDA 컨텍스트 생성 전에 nvidia-smi 물리 UUID로 잡습니다. 같은 운영체제 사용자의 모든 프로젝트가 /tmp의 공통 UUID 잠금을 사용하고, 프로젝트 service/gpu-locks에는 실제 잠금 정보를 기록합니다. 실제 CUDA 장치 UUID와 잠근 UUID가 다르면 실행을 중지합니다. GPU 초기연산을 포함한 전체 작업의 하드 timeout은 주 에이전트의 launch_job.py가 담당합니다. 직접 train.py 실행은 검사용 설명이며 운영은 wrapper를 사용합니다.
