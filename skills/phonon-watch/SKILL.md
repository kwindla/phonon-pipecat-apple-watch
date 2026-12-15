---
name: phonon-watch
description: Build, test or debug Phonon Chat on Apple Watch. Use for the foreground Pipecat HTTPS app, on-Watch Rust speech models, voice interruption, playback receipts and voice-to-voice latency.
---

# Phonon on Apple Watch

Find the checkout containing `bootstrap.sh`, `check.sh` and `pushpull/project.yml` together. Run commands from that root. Use its `README.md` for tool versions, the authorized Q8 checkpoint and SSH configuration. When installed by symlink, resolving this skill's directory can help locate the checkout. Never borrow environments, keys or model files from an unrelated project.

## Choose the smallest useful test

- **Provision** on Apple silicon with `./bootstrap.sh`. First provision normally requires network access, a nightly Rust toolchain with `rust-src` and authorized files in `models/phonon-4.5m-en-9voices/`. The script syncs a private Python environment, fetches dependencies and verifies the voice files. Re-run after Rust, ONNX packer or dependency changes. Check for the complete XcodeGen 2.49.1 installation including presets if Xcode reports duplicate unnamed products.
- **Build and test without a Watch** with `./check.sh` after provisioning. This regenerates synthetic speech with macOS `say`, runs Python, Rust and native audio checks, builds the simulator app and compiles an unsigned device app. After provisioning use `CARGO_NET_OFFLINE=true` for checks without registry access. If synthetic boundaries differ, inspect `.build/endpoint/reference.json` and the installed system voice before changing VAD thresholds.
- **Exercise conversations** with `./check.sh "$SIM"`, using a booted watchOS simulator from `xcrun simctl list devices booted`. If needed, find a watchOS UDID with `xcrun simctl list devices available` and run `xcrun simctl bootstatus "$SIM" -b`. This check includes the previous tests, installs the simulator app and replaces its process. Run one client at a time. Expect one cancelled reply followed by two successful restarts, then three turns with one interruption and two confirmed replies. Check for exit zero, `verified` with three conversations and two replies, then `done` with `result=0`, `confirmed=2` and `interrupted=1`. For a focused re-run after the check installs the app and creates `.build/endpoint/endpoint.bin` use `.build/direct/venv/bin/python -m pushpull.runner sim "$SIM" --duplex --turns 3 --interrupt-at 1`. Check for six guarded batches on the interrupted turn and `speechToListenMS` on the next. Append `--interrupt-before-reply` to test speech before playback, where the six-batch check does not apply. Omit provider and tunnel flags for local fixtures. Simulator rendering is silent. It shares the Mac CPU and network.
- **Build for hardware** with `./pushpull/build.sh device` after exporting `DEVELOPMENT_TEAM` and `PHONON_WATCH_BUNDLE_ID`. This signs and verifies an app without installing it. Use a dedicated identifier. For an authorized install, confirm the intended paired, unlocked Developer Mode Watch via `xcrun devicectl list devices`. Use `xcrun devicectl device install app --device "$WATCH" .build/push/watchos/Build/Products/Release-watchos/PushPull.app`. Preserve other installed apps.

## Run a real conversation

The launcher reads `~/.config/phonon-watch/connection` as literal `NAME=value` lines without shell quotes, exports or inline comments. Keep values and device listings private. Both `jq` and `ngrok` must be installed. `"./Watch Chat.command" --check` expects one paired developer Watch with the matching build and contacts both configured inference servers over SSH. It opens no tunnel to ngrok, captures no audio and skips launch.

For a requested live test, explain the data path and audio before launch. Use `"./Watch Chat.command"` for duplex. It opens ngrok and replaces the running app process. `--stream` alone selects half-duplex. Keep the Mac window open. The wearer taps **Start conversation** to enable capture, waits for **Listening**, then speaks. Tap **End conversation** to stop. In duplex the mic stays active during replies. The Digital Crown controls local volume. Keep the app foregrounded. Never add silent playback to prevent suspension.

- Encrypted Opus can leave the Watch before turn acceptance. The final authenticated record releases the audio key. ngrok can see metadata such as timing and sizes. The Mac sends accepted speech to Nemotron and transcript plus context to PhoneLLM. The Watch speaks locally. Use Gradium cloud transcription only when explicitly requested. Never silently switch providers.
- A pairing in the device-only Keychain authorizes fresh conversations via `/start`. Each has its own key and history. When testing restarts on hardware, try **End → Start**, then quit and reopen the Watch app from its icon with the same Mac launcher still running. Verify a complete reply and a follow-up in both cases. An injected developer launch alone misses Keychain restore failures. Control-C ends the Mac service. Relaunch from the Mac to pair again.
## Diagnose a failed relaunch

For a diagnosis alone, use existing Watch status and terminal evidence. Avoid reconnecting, running `--check`, installing or starting another conversation. A missing receipt leaves playback uncertain. Never automatically replay the question or spoken answer. Keep pairing material, URLs, IDs, user text, audio, raw logs, weights and signed products private.

| Observation | What to check |
| --- | --- |
| **Launch from Mac** on icon open | Pairing restore failed before networking. Inspect `WatchPairing.swift` and `Launch.load`. A one-shot launch can clear a reusable pairing. |
| **Check Mac connection** after Start | Check whether the original launcher and tunnel survived. A new **Conversation N started** means the Mac accepted `/start`, but its response may have been lost. Failure before link creation can leave no end receipt. |
| **Turn 1 upload opened** | Conversation authentication worked. Separate upload, reply pull and playback confirmation. If speech was audible, check unconditional digest generation after restore without developer environment variables. |
| Unexpected end | Inspect `stopCause` and whether the app left the foreground. Only raw runner receipts include `watchFailure` and `macFailures`. The launcher filters these out. |

## Preserve these invariants

1. In `endpoint/Detector.swift` use captured sample time. The 16 kHz input arrives in 80 ms batches. Give Smart Turn exactly 3,200 real quiet samples after the last positive Silero frame. Wait until they exist, even when Silero has already changed state. Invalidate a pending decision on resumed speech. Network stalls provide no silence.
2. In `pushpull/App/Duplex.swift` keep one voice-processed graph. Gate interruption for the first 500 ms measured from first playout using capture timestamps. Keep startup echo out of the next turn. Preserve genuine speech in bounded local pre-roll. Stop synthesis and await the interruption acknowledgement before uploading the next turn.
3. Keep Opus state serial. The current format uses 40 bytes per 320 samples. Flush the 104-sample encoder delay before trimming on the Mac. Check `Watch/VoiceEncoder.swift` and `direct/opus.py` against `tests/opus.c`. Coordinate wire changes in `pushpull/App/Link.swift`, `pushpull/streaming.py` and `pushpull/agent.py`.
4. Feed ordered PhoneLLM deltas into `clauses.py`. Phonon consumes committed text and streams PCM while generating it. Use `PhononSpeaker.prepare` and `speakStream` on the main actor with a cancellable provider. Keep model work, locks and allocation outside the real-time callback. Four native slots form a group within a live reply of up to 24 clauses, each at most 160 characters. Confirm ordered digests after playback drains. Never log text fingerprints.
5. The **Speaking** number estimates time from last detected speech to first generated PCM. Check that `displayedResponseMS` approximates `endpointMS + firstPCMFromDecisionMS` within rounding. Separate first and warm turns, failed and interrupted turns, `renderFromDecisionMS` on hardware and `offlineFromDecisionMS` in simulation. Acoustic onset requires a separate measurement. Keep Watch and Mac clocks separate.
