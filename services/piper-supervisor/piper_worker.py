"""Single-command-at-a-time Piper inference worker for the Rust supervisor."""

import io
import json
import os
import re
import sys
import wave
from glob import glob

from piper import PiperVoice

VOICES_DIR = os.environ.get("PIPER_VOICES_DIR", "/voices")
DEFAULT_VOICE = os.environ.get("PIPER_DEFAULT_VOICE", "en_US-lessac-medium")
_STRIP_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "一-鿿㐀-䶿　-〿＀-￯぀-ゟ゠-ヿ가-힯‍️"
    "]+",
    flags=re.UNICODE,
)


def send(event: dict) -> None:
    sys.stdout.write(json.dumps(event, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> None:
    voices = {
        os.path.basename(path)[: -len(".onnx")]: PiperVoice.load(path)
        for path in glob(os.path.join(VOICES_DIR, "*.onnx"))
    }
    if not voices:
        send({"event": "startup_error", "error": "no voices loaded"})
        return
    send({"event": "ready"})
    for line in sys.stdin:
        try:
            command = json.loads(line)
            if command.get("command") != "synthesize":
                raise ValueError("unknown worker command")
            voice = voices.get(command.get("voice")) or voices.get(DEFAULT_VOICE)
            if voice is None:
                raise ValueError("requested/default voice is unavailable")
            text = _STRIP_RE.sub("", command.get("text", "")).strip()
            output = io.BytesIO()
            with wave.open(output, "wb") as wav:
                voice.synthesize_wav(text, wav)
            output_path = command["output_path"]
            with open(output_path, "wb") as wav_file:
                wav_file.write(output.getvalue())
            send({"event": "completed", "output_path": output_path})
        except Exception as error:
            send({"event": "error", "error": str(error)})


if __name__ == "__main__":
    main()
