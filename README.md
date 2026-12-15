# Phonon on Apple Watch

**[Phonon Apple Watch skill](skills/phonon-watch/SKILL.md)** · Use `$phonon-watch` in Codex to build a voice agent, verify interruptions in the simulator, diagnose a Watch that won’t reconnect, or trace latency from speech to first audio.

<p align="center">
  <a href="https://www.youtube.com/shorts/nFyd0yUzfco">
    <img src="https://i.ytimg.com/vi/nFyd0yUzfco/oar2.jpg" width="200" alt="Phonon speaking on Apple Watch with live microphone, Silero and Smart Turn traces">
    <br>
    <strong>▶ Watch Phonon Chat on Apple Watch · 1:17</strong>
  </a>
</p>

## Install the skill

Install the skill from the project root. This creates a link so updates follow the checkout and leaves any existing installation alone.

```bash
skills_dir="$(printenv CODEX_HOME || printf '%s/.codex' "$HOME")/skills"
mkdir -p "$skills_dir"
if [ ! -e "$skills_dir/phonon-watch" ] && [ ! -L "$skills_dir/phonon-watch" ]; then
  ln -s "$PWD/skills/phonon-watch" "$skills_dir/phonon-watch"
fi
```

After setup, try this request in Codex.

> Use `$phonon-watch` to test interruption and restart on a watchOS simulator with synthetic speech. Keep the physical Watch and live services untouched.

## Phonon Chat

The reference app is a full-duplex voice assistant for Apple Watch and macOS built with Pipecat. Tap **Start conversation**, wait for **Listening**, and ask a question. Speak over a long answer to interrupt it. Turn the Digital Crown to adjust volume. Tap **End conversation** and start again for a fresh history.

Three synchronized traces show the last three seconds of microphone level, Silero speech probability and Smart Turn decisions. They freeze when the conversation stops. The app keeps its SwiftUI screen visible and needs to stay in the foreground.

## How a turn works

We wanted the Watch to decide when you finished speaking even when the network stalls. Local endpoint detection lets the app use HTTPS without a fixed uplink jitter buffer or a system call screen.

1. **Apple Watch** runs Apple voice processing for echo control and Rust inference for Silero VAD and Pipecat Smart Turn v3.2. Smart Turn sees 200 ms of real trailing silence. During playback the app gives echo cancellation 500 ms to settle before accepting interruptions.
2. **Watch to Mac** streams encrypted 20 ms Opus packets through an ngrok HTTPS tunnel while you speak. Only the final authenticated message of an accepted turn releases the audio key. The relay can observe timing and traffic sizes.
3. **Mac** decodes the accepted turn and feeds it to a Pipecat pipeline. Over private SSH forwards, NVIDIA Nemotron 3 Speech English 0.6B Q8 on a Linux GPU transcribes the utterance. PhoneLLM Mini Alpha 2 RC3 NVFP4 receives text with up to six previous exchanges and streams its answer.
4. **Mac to Watch** returns committed clauses over encrypted HTTPS as the Watch requests them. The Watch starts speaking before the whole answer is ready. Phonon 5M + 3M Q8 synthesizes Reuben’s voice locally in Rust and streams 24 kHz mono PCM to the speaker.

The millisecond readout beside **Speaking** estimates the time from the last detected speech to the first generated PCM. It includes endpoint detection, transport, transcription, the first reply clause and synthesis startup. Actual speaker output comes later.

In one four-turn test on an earlier physical prototype, three replies measured 1,043, 1,074 and 1,513 ms. The wearer interrupted the other reply. Build 11 has simulator coverage. Physical validation of this source package is pending.

## Build and test on a Mac

Use Apple silicon, Xcode with a watchOS SDK and simulator runtime, XcodeGen 2.49.1 with its presets, CMake, uv, Python 3.12.8 and rustup. We tested with Xcode 27.2. Set `XCODEGEN` to the executable if it’s outside your PATH.

Supply the authorized [Gradium voice checkpoint](https://huggingface.co/gradium/phonon-hda192pw.15/tree/4153a7aa1f84529ad779a4fdd4debd00aa11d3ba) in `models/hda192pw.15/`. Include `config.json`, `tokenizer.json`, `model.q8.gguf` and the model’s `README.md`. The bootstrap script fetches dependencies, builds libopus and the Rust libraries, packs the Pipecat ONNX graphs and checks the six assets against `pushpull/assets.sha256`.

```bash
rustup toolchain install nightly-2026-12-13 --component rust-src
./bootstrap.sh
xcrun simctl list devices available
```

Set `SIM` to a watchOS simulator UDID. The following checks install the simulator app and run synthetic conversations with no mic or remote inference.

```bash
xcrun simctl bootstatus "$SIM" -b
./check.sh "$SIM"
```

Run `./check.sh` without a simulator ID for the Python, Rust and native audio tests and both simulator and unsigned device builds only.

## Connect existing inference servers

For hardware, install `jq` and configure ngrok with an HTTPS endpoint on the `ngrok.app` domain. Set up known SSH host keys and noninteractive authentication for your server aliases. The Mac opens Unix sockets forwarded to each server’s loopback address. The servers can share one machine.

Create `~/.config/phonon-watch/connection` with literal `NAME=value` lines. Replace these examples with your own settings. Keep credentials in the SSH and ngrok clients.

```text
PHONON_WATCH_BUNDLE_ID=com.example.phonon.chat
PHONON_ASR_HOST=asr-host
PHONON_LLM_HOST=llm-host
```

- **ASR** defaults to port `18085`. `GET /v1/models` must report a single `.nemotron-speech-streaming-en-0.6b.q8_0.gguf` entry with capability `transcription` and device `cuda`. `POST /v1/audio/transcriptions` accepts a multipart 16 kHz mono WAV, `language=en` and `model`, returning JSON with `text`.
- **LLM** defaults to port `8080`. `GET /v1/models` must report `phonellm-mini-a2rc3-nvfp4` under `/model`. `POST /v1/chat/completions` streams OpenAI-compatible text deltas over SSE, ending with `finish_reason="stop"` and `data: [DONE]`. If the server streams a different alias, set `PHONON_LLM_ALIAS` to that name. Both names must be listed under the same root.
- Override ports, model name and root with `PHONON_ASR_PORT`, `PHONON_LLM_PORT`, `PHONON_LLM_MODEL` and `PHONON_LLM_ROOT`. The lower-level runner’s optional `--env-file` selects cloud Gradium transcription and sends speech off-site. The launcher uses Nemotron.

## Run on a Watch

Export `DEVELOPMENT_TEAM` and the same `PHONON_WATCH_BUNDLE_ID` in the build shell. Use a dedicated bundle ID and set `WATCH` to the intended paired, unlocked Developer Mode Watch. The launcher expects exactly one such Watch.

```bash
./pushpull/build.sh device
xcrun devicectl device install app --device "$WATCH" .build/push/watchos/Build/Products/Release-watchos/PushPull.app
"./Watch Chat.command" --check
"./Watch Chat.command"
```

The check queries the Watch and both inference servers. The launcher opens the tunnel and starts the app. The microphone stays closed until you tap **Start conversation**, then stays active through replies. Leave the Mac window open for repeated conversations. Each start gets a fresh key and history. Control-C closes the tunnel and ends the pairing. Launch again from the Mac to reconnect.
