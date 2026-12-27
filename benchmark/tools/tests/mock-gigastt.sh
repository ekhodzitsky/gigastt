#!/bin/sh
set -eu

# Publish the complete argv before the test reads it. The last flag names the log.
test "$1" = serve
for last in "$@"; do :; done
case "$last" in
  */args.txt) ;;
  *) exit 2 ;;
esac
printf '%s\n' "$@" > "$last.tmp"
mv "$last.tmp" "$last"
exec sleep 30
