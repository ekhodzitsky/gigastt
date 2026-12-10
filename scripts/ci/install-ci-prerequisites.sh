#!/usr/bin/env bash
# Runner images have usable package indexes; avoid refreshing unrelated feeds
# unless installation actually needs it. Bound network waits and package locks.
set -euo pipefail

# A probe indicates reachability only. APT still selects and verifies the
# runner's existing repositories, suites, signatures and packages.
reachable_mirror() {
  local mirror=$1 codename=$2 suite status
  for suite in "$codename" "$codename-updates"; do
    status=$(curl --disable --head --fail --silent --show-error \
      --proto '=https' --connect-timeout 3 --max-time 5 \
      --output /dev/null --write-out '%{http_code}' \
      "$mirror/dists/$suite/InRelease") || return 1
    [[ $status == 200 ]] || return 1
  done
}

configure_mirror() {
  local mirror_file=$1 codename=$2 selected
  # Only the exact known runner mirror entries, not comments, unrelated URLs,
  # or alternate repository paths. Preserve trailing slash and APT options.
  local known='^[[:space:]]*https?://(azure\.)?archive\.ubuntu\.com/ubuntu/?([[:space:]]|$)'
  [[ -f $mirror_file ]] && grep -Eq "$known" "$mirror_file" || return 0

  if [[ ! $codename =~ ^[a-z]+$ ]] || ! command -v curl >/dev/null; then
    echo 'Ubuntu mirror reachability unknown; keeping runner mirror configuration.' >&2
    return 0
  fi

  # Keep the prior HTTPS preference when reachable; use the runner's official
  # Azure HTTPS mirror when it is not. At most four five-second HEAD probes.
  if reachable_mirror https://archive.ubuntu.com/ubuntu "$codename"; then
    selected=https://archive.ubuntu.com/ubuntu
  elif reachable_mirror https://azure.archive.ubuntu.com/ubuntu "$codename"; then
    selected=https://azure.archive.ubuntu.com/ubuntu
  else
    # A blocked HEAD is not proof that a cached APT install cannot succeed.
    echo 'Neither Ubuntu HTTPS mirror verified reachable; keeping runner mirror configuration.' >&2
    return 0
  fi
  echo "Using reachable Ubuntu HTTPS mirror: $selected"
  sudo sed -E -i "s@^([[:space:]]*)https?://(azure\.)?archive\.ubuntu\.com/ubuntu(/?)([[:space:]]|$)@\1${selected}\3\4@" \
    "$mirror_file"
}

apt_bounded() {
  timeout --kill-after=10s 120s sudo env DEBIAN_FRONTEND=noninteractive \
    apt-get -o DPkg::Lock::Timeout=30 -o Acquire::Retries=2 \
    -o Acquire::http::Timeout=20 -o Acquire::https::Timeout=20 "$@"
}

ubuntu_codename() (
  local ID='' VERSION_CODENAME=''
  if [[ -r /etc/os-release ]]; then
    . /etc/os-release
    if [[ $ID == ubuntu ]]; then
      printf '%s' "$VERSION_CODENAME"
    fi
  fi
)

restore_empty_sources() {
  local sources=$1 template=$2
  # Some AWS 26.04 runners have an empty sources file despite a valid template.
  if [[ -f $sources && ! -s $sources && -s $template ]]; then
    echo 'Restoring empty Ubuntu sources from the cloud-init template.' >&2
    sudo cp -- "$template" "$sources"
  fi
}

ci_main() {
  restore_empty_sources "$3" "$4"
  configure_mirror "$1" "$2"
  if ! apt_bounded install -y --no-install-recommends protobuf-compiler pkg-config libssl-dev; then
    apt_bounded update
    apt_bounded install -y --no-install-recommends protobuf-compiler pkg-config libssl-dev
  fi

  protoc --version
  pkg-config --exists openssl
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  ci_main \
    /etc/apt/apt-mirrors.txt \
    "$(ubuntu_codename)" \
    /etc/apt/sources.list.d/ubuntu.sources \
    /etc/cloud/templates/sources.list.ubuntu.deb822.tmpl
fi
