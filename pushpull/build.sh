#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mkdir -p .build/push/Models
mkdir -p .build/push/Models/hda192pw.15
cp .build/Models/hda192pw.15/{README.md,config.json,tokenizer.json,model.q8.gguf} .build/push/Models/hda192pw.15/
sed -n 's|  models/|  .build/push/Models/|p' pushpull/assets.sha256 | shasum -a 256 -c - >/dev/null
[[ $(find .build/push/Models -type f | wc -l) -eq 4 ]] && [[ -z $(find .build/push/Models -type l -print -quit) ]] || exit 1
case "${1:-}" in
 sim) sdk=watchsimulator; dest='generic/platform=watchOS Simulator'; flags=(CODE_SIGNING_ALLOWED=NO) ;;
 device) sdk=watchos; dest='generic/platform=watchOS'
   flags=("PHONON_WATCH_BUNDLE_ID=${PHONON_WATCH_BUNDLE_ID:?Set your app identifier}" "DEVELOPMENT_TEAM=${DEVELOPMENT_TEAM:?Set signing team}") ;;
 *) echo "usage: $0 sim|device" >&2; exit 2;;
esac
gen="${XCODEGEN:-xcodegen}"
[[ $("$gen" version) == "Version: 2.49.1" ]] || { echo "Install XcodeGen 2.49.1 with presets" >&2; exit 1; }
"$gen" generate --spec pushpull/project.yml >/dev/null
out=".build/push/$sdk"
xcodebuild -quiet -project pushpull/PushPull.xcodeproj -scheme PushPull -configuration Release \
 -derivedDataPath "$out" -destination "$dest" "${flags[@]}" build
app="$out/Build/Products/Release-$sdk/PushPull.app"
if [[ $sdk == watchos ]]; then codesign --verify --strict --deep "$app"; fi
test ! -f "$app/Relay.json"
echo "$app"
