# Third-party components

The checkout contains source and dependency specifications. Provision the model, voice and build dependencies separately. Preserve their license and attribution files.

| Component | Where it comes from |
| --- | --- |
| Xiph Opus 1.6.1 | `build-opus.sh` verifies the source archive. [Opus notices](Watch/OpusLicense.txt) accompany the Watch app. |
| Gradium Phonon | `native/Cargo.lock` pins the `ptts` and `xn` crates. Both offer MIT or Apache-2.0 licensing. Gradium releases the [Phonon 4.5M English weights, tokenizer and nine voices](https://huggingface.co/gradium/phonon-4.5m-en-9voices) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). |
| Pipecat | `pushpull/requirements.lock` pins the BSD-2-Clause Pipecat package and its dependencies. The packers use its Silero VAD and Smart Turn v3.2 ONNX files. The resulting Rust data is embedded at compile time. Check the model terms separately before sharing app binaries. |
| sysctl 0.6.0 | The bootstrap script verifies the MIT-licensed crate and locally extends its Darwin target selection to watchOS. `pushpull/sysctl.sha256` identifies the patched Rust files. |
| Other dependencies | Resolve versions from the three Cargo lockfiles and the Python lockfile. Consult each package’s distributed license and notices for its terms. |

The client connects to independently provisioned transcription and language-model services. This project includes neither their server implementations nor their weights.
