#!/bin/bash
# Offline checks for an already provisioned build. Optional booted simulator UDID.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
py=.build/direct/venv/bin/python
"$py" endpoint/reference.py
"$py" -m unittest discover -s pushpull -t .
"$py" -m unittest callcheck.test_phonellm
"$py" -m unittest discover -s tests
for lib in native/smart-turn native/silero; do
  cargo +"${PHONON_RUST:-nightly-2026-12-13}" test --release --locked --manifest-path "$lib/Cargo.toml"
done
for name in render duplex; do
  xcrun clang -fobjc-arc -fblocks -framework Foundation -framework AVFAudio -fsanitize=address,undefined "tests/$name.m" -o ".build/$name"
  ".build/$name"
done
xcrun clang -fsanitize=address,undefined tests/opus.c -L.build/opus/macosx -lopus -Wl,-rpath,"$PWD/.build/opus/macosx" -o .build/codec
.build/codec
pushpull/build.sh sim
xcodebuild -quiet -project pushpull/PushPull.xcodeproj -scheme PushPull -configuration Release \
  -derivedDataPath .build/push/unsigned -destination 'generic/platform=watchOS' PHONON_WATCH_BUNDLE_ID=org.example.PhononChat CODE_SIGNING_ALLOWED=NO build
if [[ $# == 1 ]]; then
  xcrun simctl install "$1" .build/push/watchsimulator/Build/Products/Release-watchsimulator/PushPull.app
  "$py" -m pushpull.runner sim "$1" --sessions 3 --turns 1 --duplex --fault cancel-reply
  "$py" -m pushpull.runner sim "$1" --turns 3 --duplex --interrupt-at 1
fi
