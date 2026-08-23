#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMPOSE_FILE="$ROOT/compose.yml"
ACTION="${1:-up}"

case "$ACTION" in
    up)
        "$ROOT/scripts/fetch-piper-voice.sh"
        docker compose -f "$COMPOSE_FILE" up --detach --wait piper vad
        ;;
    down)
        docker compose -f "$COMPOSE_FILE" stop piper vad
        docker compose -f "$COMPOSE_FILE" rm --force piper vad
        ;;
    status|ps)
        docker compose -f "$COMPOSE_FILE" ps
        ;;
    logs)
        shift
        docker compose -f "$COMPOSE_FILE" logs --follow "$@"
        ;;
    *)
        echo "usage: $0 {up|down|status|logs [service]}" >&2
        exit 2
        ;;
esac
