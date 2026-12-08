#!/usr/bin/env bash
set -euo pipefail
umask 077

destination=${1:?private install directory}
version=v1.4.0
asset="age-${version}-linux-amd64.tar.gz"
archive_sha=63d2f666efd5456eff86c956449ecb322f2b6eb6c5a5af4714ebb318650867cd
mkdir -m 700 -- "$destination"
archive="$destination/$asset"

if [[ $# == 2 ]]; then
    # The same verified public archive can be supplied by local tests.
    cp -- "$2" "$archive"
else
    curl --silent --show-error --fail --location --proto '=https' --proto-redir '=https' \
        --connect-timeout 10 --max-time 50 --max-filesize 19429511 \
        --output "$archive" "https://github.com/FiloSottile/age/releases/download/$version/$asset"
fi
[[ $(stat -c %s -- "$archive") == 19429511 ]]
printf '%s  %s\n' "$archive_sha" "$archive" | sha256sum --check --status
for tool in age age-keygen; do
    tar -xOzf "$archive" "age/$tool" > "$destination/$tool"
    chmod 700 -- "$destination/$tool"
    [[ $("$destination/$tool" --version) == "$version" ]]
done
