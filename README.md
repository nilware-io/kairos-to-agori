# Καιρός · to-agori

**A child that listens and talks at the same time.** to-agori ("the boy") is **the first model of [KAIROS](https://github.com/nilware-io/kairos)** (design version Ο5δ): a small full-duplex voice model for Greek. It works on audio only, with no text in between, and runs entirely in the browser on WebGPU.

<p align="center"><img src="docs/screenshot.png" width="300" alt="to-agori running as a PWA on an iPhone"></p>

**Live:** https://ornio.nilware.io/kairos/ (Greek / English UI, installable as an app)

- **Audio:** [Mimi](https://github.com/kyutai-labs/moshi) codec, frozen, 12 codebooks.
- **"Canvas of the future":** a temporal transformer plus a diffusion canvas over the coming seconds, with a speak gate. The canvas3 / 5 models use 40 ms frames.
- **Phonetic mind (canvas5):** a Υ6Φ trunk with heard and thought symbol events.
- **In training:** to-agori-r6 (canvas6), Greek + English, with symbol encoder / decoder bridges into the diffusion space.

| path | what |
|---|---|
| `canvas/` | models, training and data prep (PyTorch) |
| `canvas/web/app` | the web app (Vite, React, MUI, PWA) |
| `canvas/web/gpu` | WebGPU engine (WGSL kernels, Mimi, canvas, mind) |
| `canvas/web/engine` | WASM engine (Rust / candle) |
| `gen_v2/`, `tts_eval/` | dialog generation and TTS evaluation |

Data, checkpoints and weights are not in the repository. Design docs (ΚΑΙΡΟΣ Ο5δ) and the model page: [wiki](https://github.com/nilware-io/kairos-to-agori/wiki).

MIT © 2026 nilware.io. Mimi: Kyutai, CC-BY 4.0.
