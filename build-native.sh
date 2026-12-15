#!/bin/bash
set -eu
cd "$(dirname "$0")"
export WATCHOS_DEPLOYMENT_TARGET=11.0
for target in aarch64-apple-watchos-sim aarch64-apple-watchos; do
  cargo +"${PHONON_RUST:-nightly-2026-12-13}" build --locked -Zbuild-std=std,panic_abort --manifest-path native/Cargo.toml --release --target "$target"
done
