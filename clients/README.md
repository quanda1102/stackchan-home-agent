# Fake StackChan CLI

`fake_stackchan.py` is a standalone end-user client. It bootstraps through OTA,
opens the Xiaozhi WebSocket with canonical device headers, exchanges protocol-v1
hello, and sends/receives raw Opus frames exactly like StackChan.

Typed text is not injected as an STT result. The client asks Piper to speak it,
resamples the returned WAV to 16 kHz mono, encodes 60 ms Opus packets, and sends:

```text
listen.start -> binary Opus frames -> listen.stop
```

This means the backend still exercises its real ASR, agent, tools, memory, TTS,
and Xiaozhi output path.

## Run

Start the agentrs backend and its configured voice/model services, then run:

```bash
scripts/stack.sh up       # Faster-Whisper + Piper + Silero VAD + agentrs
uv run clients/fake_stackchan.py
```

See `docs/local-voice-services.md` for the Faster-Whisper setup and why the stock
StackChan protocol requires backend ASR/TTS.

The script declares its `websockets` dependency using PEP 723, so `uv` creates
the environment automatically. System `libopus` is required; on macOS:

```bash
brew install opus
```

Useful options:

```bash
uv run clients/fake_stackchan.py \
  --ota http://127.0.0.1:8003/xiaozhi/ota/ \
  --piper http://127.0.0.1:8101/v1/audio/speech \
  --voice en_US-lessac-medium \
  --play
```

Interactive commands:

- Plain text: synthesize it and send it as a device utterance.
- `/wav PATH`: send an existing uncompressed mono PCM16 WAV.
- `/abort`: interrupt the current agent turn.
- Typing a new utterance while a reply is active automatically sends `abort`.
- `/quit`: close the device connection.

`--play` decodes downstream 24 kHz Opus and plays it with `afplay` or `ffplay`.
Use `--save-audio-dir DIR` to retain decoded reply WAV files. By default audio
is decoded for protocol validation and temporary files are removed.

Run the standalone audio/Opus checks with:

```bash
uv run --with 'websockets>=14,<16' python -m unittest clients/test_fake_stackchan.py -v
```
