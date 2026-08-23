# Local voice services

The stock CoreS3/Xiaozhi wire protocol sends microphone audio upstream as Opus.
It does not send the user's transcript. The backend therefore needs an ASR
service for voice turns. Conversely, the backend sends reply text only as display
metadata; StackChan expects downstream Opus for audible speech, so TTS also lives
on the backend.

## Faster-Whisper model cache

The Compose ASR service uses `faster-whisper` with a CTranslate2 Medium model:

- model: `medium`
- device: `cpu`
- compute type: `int8`
- host Hugging Face cache: `~/whisper-models`

The host cache is mounted read-only at
`/home/whisper/.cache/huggingface/hub`. The container runs with Hugging Face
offline mode enabled, so startup fails instead of downloading a missing model.
The expected cache includes the CTranslate2 repository for
`Systran/faster-whisper-medium`; a whisper.cpp `ggml-medium.bin` cannot be used.

Start the complete stack with:

```bash
scripts/stack.sh up
```

The endpoint matches agentrs' default:

```text
AGENTRS_WHISPER_URL=http://127.0.0.1:8082/inference
```

Defaults can be overridden in the local `.env` without editing Compose:

```dotenv
AGENTRS_WHISPER_CACHE_PATH=${HOME}/whisper-models
AGENTRS_WHISPER_MODEL_NAME=medium
AGENTRS_WHISPER_DEVICE=cpu
AGENTRS_WHISPER_COMPUTE_TYPE=int8
AGENTRS_WHISPER_LANGUAGE=vi
AGENTRS_WHISPER_THREADS=6
```

Use `auto` for mixed languages. Pin `vi` when Vietnamese dominates and language
detection latency or mistakes matter.

## Why text-only device input is not the default

A custom client or custom firmware could define a new text-input message and let
agentrs bypass ASR. That is useful as a separate debug transport, but it is not
StackChan compatibility: protocol v1 binary upstream frames are raw 16 kHz mono
Opus, while `stt` is a server-to-device display event. The `listen.detect.text`
field is only the locally detected wake phrase.

CoreS3 can perform wake-word detection, VAD and audio DSP. Running Whisper and a
full Piper voice on its ESP32-S3/8 MB PSRAM would not be a practical replacement
for backend ASR/TTS.

## Piper and Silero VAD sidecars

For the canonical all-container runtime, start agentrs, Whisper, Piper and VAD
together with:

```bash
scripts/stack.sh up
```

Compose runs the public Whisper endpoint through the Rust process supervisor,
with two preloaded Faster-Whisper workers by default. Each worker loads
`WhisperModel("medium", device="cpu", compute_type="int8")`. This makes barge-in
a hard cancel: the active worker is killed and reaped before cancellation is
acknowledged, while the other worker remains available. Tune the bounded pool
with `AGENTRS_WHISPER_WORKER_COUNT`, `AGENTRS_WHISPER_QUEUE_CAPACITY` and
`AGENTRS_WHISPER_TERMINAL_JOB_LIMIT`.

Run the reproducible ASR reclamation gate with:

```bash
scripts/audit-cancellation.sh whisper-gate
```

Only the LLM provider remains external. For host-side Rust development, `cargo
run` still connects to TTS and VAD rather than starting them. Start just those
sidecars with:

```bash
scripts/voice-sidecars.sh up
```

The first run downloads the configured Piper voice and pulls pinned digests of
Warble's published, contract-compatible Piper and VAD sidecar images. The
containers bind only to loopback and publish the defaults used by agentrs:

```text
AGENTRS_PIPER_URL=http://127.0.0.1:8001/v1/audio/speech
AGENTRS_PIPER_VOICE=en_US-lessac-medium
AGENTRS_VAD_URL=ws://127.0.0.1:8005/vad
```

Manage them with:

```bash
scripts/voice-sidecars.sh status
scripts/voice-sidecars.sh logs piper
scripts/voice-sidecars.sh logs vad
scripts/voice-sidecars.sh down
```

The full stack also runs a separate test-input Piper endpoint on
`http://127.0.0.1:8101/v1/audio/speech`. The fake StackChan uses it by default,
so synthesizing typed user input cannot consume the backend TTS worker during a
barge-in test.

The Piper model is kept under the ignored `.local/models/piper` directory.
Set `AGENTRS_PIPER_VOICE` before `up` to download and select another voice. VAD
uses Silero's ONNX model, which its Python package caches inside the container.
