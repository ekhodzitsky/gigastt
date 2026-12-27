# Loaded by the Rust fixture in a fresh Bash process.
timeout() (
  echo "$*" >> "$CALLS"
  case "$*" in
    *" update") [ "$FAIL_UPDATE" = 0 ] ;;
    *) if [ "$FAIL_INSTALL" = 1 ] && [ ! -f "$CALLS.failed" ]; then
         : > "$CALLS.failed"
         exit 1
       fi ;;
  esac
)

curl() (
  set -eu
  url=${!#}
  printf '%s\t' "$@" >> "$PROBES"
  printf '\n' >> "$PROBES"
  while IFS=$'\t' read -r key code status; do
    if [ "$key" = "$url" ]; then
      printf '%s' "$status"
      exit "$code"
    fi
  done < "$PROBE_RESPONSES"
  printf '000'
  exit 28
)

# Exercise the real sed expression without relying on GNU or BSD -i syntax.
sudo() (
  set -eu
  if [ "$1" = cp ]; then
    [[ $# = 4 && $2 = -- && $3 = "$SOURCES_TEMPLATE" && $4 = "$SOURCES_FILE" ]] || exit 1
    exec cp -- "$3" "$4"
  fi
  [[ $# = 5 && $1 = sed && $2 = -E && $3 = -i && $5 = "$MIRROR_FILE" ]] || exit 1
  sed "$2" "$4" "$5" > "$MIRROR_FILE.tmp"
  mv "$MIRROR_FILE.tmp" "$MIRROR_FILE"
)

protoc() { [ "$FAIL_TOOL" != protoc ]; }
pkg-config() { [ "$FAIL_TOOL" != pkg-config ]; }

source "$1"
ci_main "$2" "$3" "$4" "$5"
