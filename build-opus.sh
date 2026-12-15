#!/bin/bash
# Build Xiph libopus for the Mac, Watch simulator and device. Source and binaries stay local.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build/opus
cd .build/opus
src=opus-1.6.1
sha=6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1
if ! test -f "$src.tar.gz"; then
    curl --proto '=https' --proto-redir '=https' -fsSL --retry 2 "https://downloads.xiph.org/releases/opus/$src.tar.gz" -o "$src.tar.gz.part"
    echo "$sha  $src.tar.gz.part" | shasum -a 256 -c -
    mv "$src.tar.gz.part" "$src.tar.gz"
fi
echo "$sha  $src.tar.gz" | shasum -a 256 -c -
test -d "$src" || tar xzf "$src.tar.gz"
for sdk in macosx watchsimulator watchos; do
    settings=(-DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_SYSROOT="$(xcrun --sdk "$sdk" --show-sdk-path)")
    if test "$sdk" = macosx; then
        settings+=(-DOPUS_BUILD_SHARED_LIBRARY=ON)
    else
        settings+=(-DCMAKE_SYSTEM_NAME=watchOS -DCMAKE_OSX_DEPLOYMENT_TARGET=11.0 -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY)
    fi
    cmake -S "$src" -B "$sdk" -DCMAKE_BUILD_TYPE=Release -DOPUS_BUILD_TESTING=OFF "${settings[@]}"
    cmake --build "$sdk" --parallel 8 --target opus
done
