#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VOICE="${AGENTRS_PIPER_VOICE:-en_US-lessac-medium}"
MODEL_DIR="${AGENTRS_PIPER_MODEL_DIR:-$ROOT/.local/models/piper}"

case "$VOICE" in
    *_*-*-*) ;;
    *)
        echo "invalid Piper voice id: $VOICE" >&2
        echo "expected format such as en_US-lessac-medium" >&2
        exit 2
        ;;
esac

language="${VOICE%%_*}"
locale="${VOICE%%-*}"
remainder="${VOICE#*-}"
speaker="${remainder%-*}"
quality="${remainder##*-}"
voice_path="$language/$locale/$speaker/$quality/$VOICE"
base_url="https://huggingface.co/rhasspy/piper-voices/resolve/main/$voice_path"

mkdir -p "$MODEL_DIR"

for extension in onnx onnx.json; do
    destination="$MODEL_DIR/$VOICE.$extension"
    if [ -s "$destination" ]; then
        echo "present: $destination"
        continue
    fi

    partial="$destination.partial"
    trap 'rm -f "$partial"' EXIT
    echo "downloading: $VOICE.$extension"
    curl --fail --location --progress-bar "$base_url.$extension" --output "$partial"
    mv "$partial" "$destination"
    trap - EXIT
    echo "saved: $destination"
done
