#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ACTION="${1:-up}"
export AGENTRS_WHISPER_CACHE_PATH="${AGENTRS_WHISPER_CACHE_PATH:-${HOME}/whisper-models}"

case "$ACTION" in
    up)
        if [[ ! -d "$AGENTRS_WHISPER_CACHE_PATH" ]]; then
            echo "Faster-Whisper Hugging Face cache not found: $AGENTRS_WHISPER_CACHE_PATH" >&2
            exit 2
        fi
        "$ROOT/scripts/fetch-piper-voice.sh"
        docker compose -f "$ROOT/compose.yml" up --detach --build --wait
        ;;
    down)
        docker compose -f "$ROOT/compose.yml" down
        ;;
    status|ps)
        docker compose -f "$ROOT/compose.yml" ps
        ;;
    logs)
        shift
        docker compose -f "$ROOT/compose.yml" logs --follow "$@"
        ;;
    config)
        docker compose -f "$ROOT/compose.yml" config
        ;;
    *)
        echo "usage: $0 {up|down|status|logs [service]|config}" >&2
        exit 2
        ;;
esac
