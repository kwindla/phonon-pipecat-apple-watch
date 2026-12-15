#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
# Only stage the four pinned files, even when the HF download includes a cache.
model=phonon-4.5m-en-9voices
resources=.build/push/resources/Models
verify_models() {
  local root=$1
  [[ -d "$root" && ! -L "$root" && -z $(find "$root" -type l -print -quit) &&
     $(find "$root" -type f | wc -l) -eq 4 ]] || {
    echo "Expected only the four Phonon release files in $root" >&2
    exit 1
  }
  sed -n "s|  models/|  $root/|p" pushpull/assets.sha256 | shasum -a 256 -c - >/dev/null
}
mkdir -p "$resources/$model"
cp "models/$model/"{README.md,config.json,tokenizer.json,model.q8.gguf} "$resources/$model/"
verify_models "$resources"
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
verify_models "$app/Models"
if [[ $sdk == watchos ]]; then codesign --verify --strict --deep "$app"; fi
test ! -f "$app/Relay.json"
echo "$app"
