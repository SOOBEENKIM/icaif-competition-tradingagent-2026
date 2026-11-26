# Mac만 Dot에 연결된 경우

2026-10-15 확인: 실제 거래 호스트는 `finx-System-Product-Name`, Ubuntu 20.04.6 LTS다. 이 Codex 채팅의 호스트 접근 성공은 Dot의 직접 연결 증거가 아니다. 공식 문서에서 Dot의 개인 컴퓨터 연결은 Codex 원격 연결과 별개이며 한 대만 지원한다.

현재 공식 Linux 앱 지원 목록은 Ubuntu 24.04/26.04 등을 포함하고 Ubuntu 20.04는 포함하지 않는다. 이 알림 작업 때문에 운영체제를 업그레이드하거나 지원되지 않는 앱을 거래 워크스테이션에 설치하지 않는다.

## 기존 SSH를 이용한 연결 확인

1. Dot에 연결된 Mac에서 허용된 로컬 작업 도구를 사용한다. 기존 SSH 별칭 또는 사용자가 이미 사용하는 원격 접속 정보를 확인한다. 호스트를 추측하거나 새 키·인증·터널·방화벽을 만들지 않는다. 개인키와 인증 파일 본문은 출력하지 않는다.
2. 해당 별칭에 `BatchMode=yes`, `ConnectTimeout=10`으로 접속해 원격 `hostname`을 확인한다. 호스트 키 검사를 끄지 않는다. 인증을 새로 요구하거나 호스트 키가 확인되지 않으면 그 상태를 알린다. 키·비밀번호·토큰을 채팅으로 요청하지 않는다.
3. 원격 호스트가 정확히 `finx-System-Product-Name`인지 확인하고, 원격에서 다음 파일의 존재를 순서대로 확인해 읽는다.
   - `/home/finx_sbk/.codex/skills/icaif-round-notifier/SKILL.md`
   - `/home/ssd-990/soobeenkim/icaif_competition_tradingagent_2026/operations/official-20261012/dot-skills/icaif-round-notifier/SKILL.md`
4. 두 경로 모두 없으면 같은 이름의 Mac 파일로 대체하지 않는다. 원격 호스트와 경로를 확인해야 한다고 알린다.
5. 스킬의 조회 명령을 **SSH 원격 명령으로** 실행한다. Python·운영 폴더·인증·모델은 모두 워크스테이션에 둔다. 원격 스크립트는 기존 무료 공식 API를 GET으로 조회하며 인증정보를 제외한 보고서만 출력한다.
6. 원격의 `state/dot-notifier/snapshot.json`과 전송 상태 파일도 같은 경로에서 읽고 관리한다. Mac에 원본 인증, 제출 JSON 또는 production checkpoint를 복사하지 않는다.

원격 호스트와 최신 조회가 성공한 뒤에만 Mac을 실행 컴퓨터로 삼는 Dot 예약을 설정한다. 예약에는 확인된 SSH 별칭, 실제 원격 호스트, 스킬 경로와 원격 실행 명령을 저장한다. 같은 연결 확인을 예약 실행 때도 유지한다.

이 환경에서 Mac의 SSH 연결을 시험하지 못했다면 `Mac → 워크스테이션 연결 미검증`으로 보고한다. 사용자가 제공한 Dot의 컴퓨터 목록만으로 SSH 연결 성공을 주장하지 않는다. 기존 연결이 없으면 Mac 쪽에서 접속 설정이 필요하다는 사실과 부족한 항목만 알린다.

## 운영 조건

2026-10-15 사용자가 Mac 터미널에서 `finx_sbk@166.104.16.108:22`에 비밀번호로 로그인하고 원격 호스트명을 확인했다. 이는 해당 사용자의 대화형 비밀번호 로그인 성공이며 Dot의 비대화형 키 로그인 성공은 아니다.

사용자가 전용 키를 설정할 때는 [Mac 키 설정 스크립트](../scripts/setup_mac_ssh.sh)를 **Mac에서 직접** 실행한다. 이 스크립트는 `~/.ssh/icaif_dot_report`라는 별도 Ed25519 키를 만들고, 사용자 터미널의 비밀번호 입력으로 공개키만 서버에 추가한다. 기존 키를 덮어쓰거나 기존 authorized_keys를 교체하지 않는다. 개인키는 Mac에 남고 스크립트는 인증 내용을 출력하지 않는다. 공개키 항목의 `restrict` 옵션은 PTY·포워딩 등을 끄지만 원격 명령 자체를 보고 스크립트 하나로 제한하는 것은 아니다. 이 스킬의 조회 범위를 지킨다.

키 설정 후 Dot은 기본 키 자동 검색 대신 다음 경로를 명시해 먼저 호스트를 검증한다.

```bash
ssh -T -p 22 -i ~/.ssh/icaif_dot_report -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes finx_sbk@166.104.16.108 hostname
```

성공한 뒤 같은 SSH 옵션으로 원격 스킬 읽기와 조회를 실행한다. 개인키에 접근할 수 없거나 실패하면 새 키를 계속 만들지 말고 아직 키 연결이 검증되지 않았다고 보고한다. 사용자와 Dot이 같은 Mac 사용자 계정의 키 경로를 사용하는지도 확인한다.

- 자동 거래: 기존 워크스테이션의 systemd 서비스에서 계속 실행한다. Mac에 옮기거나 두 번째 실행기를 시작하지 않는다.
- 이 경로의 알림: Mac과 워크스테이션 양쪽 연결이 필요하다. Dot의 연결 컴퓨터를 사용하는 동안 Mac이 온라인이고 ChatGPT 앱이 실행 중이어야 한다.
- Mac이 꺼졌다고 워크스테이션의 자동 거래가 중단됐다고 단정하지 않는다. 알림 경로 중단과 거래 서비스 중단을 구분한다.
- Mac 의존 없이 알림을 받는 별도 배포는 다른 작업이다. 현재 없는 공개 서버·메시지 API·인증 복사를 임의로 만들지 않는다.

근거:
- [Dot 컴퓨터 연결과 별도 권한](https://learn.chatgpt.com/docs/dots/computers-and-apps)
- [Linux 앱 지원 환경](https://learn.chatgpt.com/docs/linux/linux-app)
