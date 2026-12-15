# Gradium Phonon on Apple Watch

Phonon Chat is a full-duplex voice assistant that runs [Gradium Phonon 4.5M](https://huggingface.co/gradium/phonon-4.5m-en-9voices), Silero VAD, and Pipecat Smart Turn locally on Apple Watch. **Median voice-to-voice latency was 1,079 ms across 15 completed replies.**

All three models run in Rust on the Watch. Silero detects speech, Smart Turn determines when the speaker has finished, and Phonon converts the reply text into speech.

A Mac runs the Pipecat pipeline and coordinates two models on an **NVIDIA GeForce RTX 5090**. [NVIDIA Nemotron 3 ASR](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/main/docs/asr/models.md#nemotron-speech-streaming-06b-cache-aware-rnnt "NVIDIA’s English streaming ASR model on GitHub") transcribes each utterance, and [Pipecat PhoneLLM Mini](https://github.com/pipecat-ai/realtime-context-standard-demo/blob/e83510bc9cadc76e8aa21a564c7f83a13581020f/server/bot.py#L217-L230 "Pipecat’s PhoneLLM Mini integration example on GitHub") streams its response. The Watch begins synthesizing the first complete clause while PhoneLLM Mini generates the rest of the reply.

**[Phonon Apple Watch skill](skills/phonon-watch/SKILL.md)** · Use `$phonon-watch` in Codex to build, test, and debug the voice assistant. [Watch the demo](https://www.youtube.com/shorts/nFyd0yUzfco) or [install the skill](#install-the-skill).

## Voice-to-voice latency budget

We measured 15 completed replies across four conversations on a physical Apple Watch running build 12. We excluded two interrupted replies. The time beside **Speaking** runs from the estimated end of the user’s speech to the first audio samples Phonon generates.

| Stage | P50 | Max |
| --- | ---: | ---: |
| Trailing silence required by Smart Turn | 200 ms | 200 ms |
| Watch audio buffering, frame alignment, and scheduling | 143 ms | 206 ms |
| Smart Turn inference and delivery of the decision | 186 ms | 194 ms |
| Final Opus encoding on the Watch | 12 ms | 19 ms |
| HTTPS transfer and request handling for the first reply | 236 ms | 311 ms |
| Decryption and Opus decoding on the Mac | 6 ms | 8 ms |
| Nemotron 3 transcription through Pipecat | 80 ms | 352 ms |
| PhoneLLM Mini generation through the first complete clause | 132 ms | 172 ms |
| Watch handoff to the speech synthesizer | 3 ms | 13 ms |
| Phonon synthesis to the first audio samples | 56 ms | 122 ms |
| **Total to first generated audio** | **1,079 ms** | **1,210 ms** |
| Audio rendering overhead | 49 ms | 81 ms |
| **Total to first rendered audio** | **1,121 ms** | **1,243 ms** |

The Watch streams encrypted audio while the user speaks, so the budget counts only work remaining after speech ends. We estimate transfer and buffering times by subtracting measured processing intervals. We calculate the median (P50) and maximum independently for each row, so the stage values may not add up to the totals.

The final row measures when the Watch audio engine began rendering the reply. We did not measure acoustic onset.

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
3. **Mac** decodes the accepted turn and feeds it to a Pipecat pipeline. Over private SSH forwards, [NVIDIA Nemotron 3 Speech English 0.6B Q8](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) on a Linux GPU transcribes the utterance. [PhoneLLM Mini Alpha 2](https://huggingface.co/pipecat-ai/phonellm-mini-alpha-2-nvfp4 "PhoneLLM Mini Alpha 2 NVFP4 model card") RC3 NVFP4 receives text with up to six previous exchanges and streams its answer.
4. **Mac to Watch** returns committed clauses over encrypted HTTPS as the Watch requests them. The Watch starts speaking before the whole answer is ready. Phonon uses the built-in Reuben voice and streams 24 kHz mono PCM to the speaker through Gradium’s [Rust inference engine](https://github.com/gradium-ai/xn-ptts).

## Phonon model

The app uses [Phonon 4.5M](https://huggingface.co/gradium/phonon-4.5m-en-9voices), the smallest English model in [Gradium’s December 2026 release](https://gradium.ai/blog/phonon-gets-smaller-dec-2026). The name counts the 4.5 million parameters in the main network. The audio decoder adds 2.7 million, for a total of 7.2 million. The 11.5 MB Q8 file includes nine built-in voices. Phonon Chat uses Reuben.

Gradium publishes the weights, tokenizer, and voices under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This repository contains no model weights. See [Gradium’s Phonon site](https://gradium.ai/phonon) and the [Rust runtime](https://github.com/gradium-ai/xn-ptts) for more information.

## Build and test on a Mac

Use Apple silicon, Xcode with a watchOS SDK and simulator runtime, XcodeGen 2.49.1 with its presets, CMake, uv, Python 3.12.8 and rustup. We tested with Xcode 27.2. Set `XCODEGEN` to the executable if it’s outside your PATH.

Request access on the [Gradium model page](https://huggingface.co/gradium/phonon-4.5m-en-9voices). If needed, sign in to the same Hugging Face account with `uvx --from huggingface-hub hf auth login`. From the project root, download the four files for the tested revision.

```bash
uvx --from huggingface-hub hf download gradium/phonon-4.5m-en-9voices \
  config.json tokenizer.json model.q8.gguf README.md \
  --revision 36894c6cb669fb9ee6cd6c733a019f0263dd7962 \
  --local-dir models/phonon-4.5m-en-9voices
```

The bootstrap script builds libopus and the Rust libraries, packs the Pipecat ONNX graphs, and checks all six assets against `pushpull/assets.sha256`. The app build verifies the four Phonon files again inside the Watch bundle.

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
