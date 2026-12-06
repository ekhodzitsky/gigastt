#!/usr/bin/env bash
# FDK is a fixture encoder only, not linked into the measured application.
set -euo pipefail
tools=$1
mkdir "$tools/fdk"
cd "$tools/fdk"
url=https://github.com/mstorsjo/fdk-aac/archive/refs/tags/v2.0.3.tar.gz
curl --disable --proto '=https' --fail --location --silent --show-error \
    --connect-timeout 15 --max-time 180 --max-filesize 10000000 -o source.tar.gz "$url"
printf '%s  %s\n' e25671cd96b10bad896aa42ab91a695a9e573395262baed4e4a2ff178d6a3a78 source.tar.gz | sha256sum --check --status
tar -xzf source.tar.gz
rev=2be19a2abbaea2261f82819d5e90bba5b8d28ed9
for item in \
    fdk_adapt.c:58fa3638f85e29d56383840998c830ad450a1cfcc9108bf3e7ad2230ae6998b1 \
    fdk_adapt.h:6918718887c9e74ae7bfb54b1329a54fff83bfda45183ced6bbd64f795b74520 \
    fdk_driver.c:7b2ffefc875145833e69bddf65808daf64a3a2929e563b11f94c5941d3bf2fe0; do
    name=${item%%:*}
    hash=${item#*:}
    curl --disable --proto '=https' --fail --silent --show-error \
        --connect-timeout 15 --max-time 60 --max-filesize 1000000 \
        -o "$name" "https://raw.githubusercontent.com/ekhodzitsky/syom/$rev/lab/fdk/$name"
    printf '%s  %s\n' "$hash" "$name" | sha256sum --check --status
done
cmake -S fdk-aac-2.0.3 -B build -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_PROGRAMS=OFF -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build --parallel 4
cmake --install build
gcc -O2 -std=c11 -Wall -Iinstall/include/fdk-aac -c fdk_adapt.c -o fdk_adapt.o
gcc -O2 -std=c11 -Wall -Iinstall/include/fdk-aac -c fdk_driver.c -o fdk_driver.o
g++ -O2 -o "$tools/fdk_driver" fdk_adapt.o fdk_driver.o install/lib/libfdk-aac.a -lm -lpthread
