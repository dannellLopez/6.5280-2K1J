#!/bin/sh
# Optional reproducible headless dependency build (Linux or macOS).
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
curl -fsSL https://codeload.github.com/mgba-emu/mgba/tar.gz/refs/tags/0.10.5 -o build/mgba.tar.gz
python3 - <<'PY'
import hashlib
from pathlib import Path
assert hashlib.sha256(Path('build/mgba.tar.gz').read_bytes()).hexdigest() == '91d6fbd32abcbdf030d58d3f562de25ebbc9d56040d513ff8e5c19bee9dacf14', 'mGBA archive checksum mismatch'
PY
tar -xzf build/mgba.tar.gz -C build
cmake -S build/mgba-0.10.5 -B build/mgba-build \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_INSTALL_PREFIX="$PWD/build/mgba-install" \
    -DBUILD_QT=OFF -DBUILD_SDL=OFF -DUSE_FFMPEG=OFF -DUSE_LIBZIP=OFF \
    -DUSE_MINIZIP=OFF -DUSE_SQLITE3=OFF -DUSE_LUA=OFF -DUSE_DISCORD_RPC=OFF \
    -DUSE_ELF=OFF -DUSE_LZMA=OFF -DBUILD_GL=OFF -DBUILD_GLES2=OFF \
    -DBUILD_GLES3=OFF -DUSE_EPOXY=OFF -DBUILD_LTO=OFF
cmake --build build/mgba-build -j 4
cmake --install build/mgba-build
make -B MGBA_PREFIX="$PWD/build/mgba-install" build/emulayer-worker
