#!/bin/bash
# 사용자가 Mac 터미널에서 직접 실행한다. 비밀번호는 SSH의 로컬 프롬프트에만 입력한다.
set -euo pipefail

if [ "$(uname -s)" != Darwin ]; then
  printf '%s\n' '이 스크립트는 Mac 전용입니다. 원격 SSH 세션에서 exit한 뒤 Mac에서 실행하세요.' >&2
  exit 2
fi

icaif_ssh_key="$HOME/.ssh/icaif_dot_report"
icaif_ssh_target='finx_sbk@166.104.16.108'
umask 077
mkdir -p "$HOME/.ssh"

if [ ! -e "$icaif_ssh_key" ] && [ ! -e "$icaif_ssh_key.pub" ]; then
  ssh-keygen -q -t ed25519 -N '' -C 'icaif-dot-report' -f "$icaif_ssh_key"
elif [ ! -f "$icaif_ssh_key" ] || [ ! -f "$icaif_ssh_key.pub" ]; then
  printf '%s\n' '전용 키 파일이 일부만 존재합니다. 기존 파일을 변경하지 않았습니다.' >&2
  exit 2
fi

printf '%s\n' '공개키를 워크스테이션에 등록합니다. 계정 비밀번호를 이 터미널에만 입력하세요.'
ssh -T -p 22 -o ConnectTimeout=10 -o StrictHostKeyChecking=yes \
  -o PreferredAuthentications=password -o PubkeyAuthentication=no -o NumberOfPasswordPrompts=1 \
  "$icaif_ssh_target" '
set -eu
[ "$(hostname)" = "finx-System-Product-Name" ] || exit 3
umask 077
mkdir -p "$HOME/.ssh"
touch "$HOME/.ssh/authorized_keys"
IFS= read -r icaif_public_key
case "$icaif_public_key" in
  "ssh-ed25519 "*) ;;
  *) printf "%s\n" "예상한 공개키 형식이 아닙니다." >&2; exit 4 ;;
esac
icaif_authorized_line="restrict $icaif_public_key"
if ! grep -Fqx -- "$icaif_authorized_line" "$HOME/.ssh/authorized_keys"; then
  printf "\n%s\n" "$icaif_authorized_line" >> "$HOME/.ssh/authorized_keys"
fi
' < "$icaif_ssh_key.pub"

icaif_verified_host=$(ssh -T -p 22 -i "$icaif_ssh_key" -o IdentitiesOnly=yes \
  -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes \
  "$icaif_ssh_target" hostname)
if [ "$icaif_verified_host" != finx-System-Product-Name ]; then
  printf '%s\n' '키 로그인 검증에서 예상한 원격 호스트를 확인하지 못했습니다.' >&2
  exit 3
fi
printf '%s\n' 'SSH 키 로그인 확인 완료: finx-System-Product-Name' \
  'Dot에서 -i ~/.ssh/icaif_dot_report -o IdentitiesOnly=yes -o BatchMode=yes 옵션을 사용하세요.' \
  '이 스크립트는 예약이나 알림을 등록하지 않았습니다.'
