#!/bin/bash
# Local build on Apple silicon. Supply the authorized Q8 checkpoint separately.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
unset WATCHOS_DEPLOYMENT_TARGET SDKROOT
venv=.build/direct/venv
py=$venv/bin/python
if [[ ! -x $py ]]; then uv venv --python 3.12.8 "$venv"; fi
uv pip sync --python "$py" --require-hashes pushpull/requirements.lock
uv pip check --python "$py"
"$py" smartturn/pack.py
"$py" silero/pack.py
shasum -a 256 -c pushpull/assets.sha256
dir=.build/Models/hda192pw.15
mkdir -p "$dir"
cp models/hda192pw.15/{config.json,tokenizer.json,model.q8.gguf,README.md} "$dir/"
mkdir -p .build/opus
archive=.build/sysctl.crate
if [[ ! -f $archive ]]; then
  curl --proto '=https' --proto-redir '=https' -fsSL --retry 2 https://static.crates.io/crates/sysctl/sysctl-0.6.0.crate -o "$archive.part"
  echo "01198a2debb237c62b6826ec7081082d951f46dbb64b0e8c7649a452230d1dfc  $archive.part" | shasum -a 256 -c -
  mv "$archive.part" "$archive"
fi
echo "01198a2debb237c62b6826ec7081082d951f46dbb64b0e8c7649a452230d1dfc  $archive" | shasum -a 256 -c -
if [[ ! -f .build/sysctl/.patched ]]; then
  mkdir -p .build/sysctl
  tar -xzf "$archive" --strip-components=1 -C .build/sysctl
  find .build/sysctl/src -name '*.rs' -exec sed -i '' 's/target_os = "visionos"/target_os = "visionos", target_os = "watchos"/g' {} +
  touch .build/sysctl/.patched
fi
shasum -a 256 -c pushpull/sysctl.sha256 >/dev/null
./build-opus.sh
export WATCHOS_DEPLOYMENT_TARGET=11.0
./build-native.sh
for lib in native/smart-turn native/silero; do
  cargo +"${PHONON_RUST:-nightly-2026-12-13}" test --release --locked --manifest-path "$lib/Cargo.toml"
  for triple in aarch64-apple-watchos-sim aarch64-apple-watchos; do
    cargo +"${PHONON_RUST:-nightly-2026-12-13}" build --release --locked --manifest-path "$lib/Cargo.toml" --target "$triple" -Zbuild-std=std,panic_abort
  done
done
