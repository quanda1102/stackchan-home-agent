#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "$0")/.." && pwd)"
mode="${1:-piper-baseline}"
piper_slo_seconds="${AGENTRS_PIPER_CANCEL_SLO_SECONDS:-0.250}"
whisper_slo_seconds="${AGENTRS_WHISPER_CANCEL_SLO_SECONDS:-0.500}"

piper_payload='{"input":"This cancellation audit deliberately keeps the synchronous Piper inference busy. The human has already interrupted this response, so all remaining speech work should stop. This cancellation audit deliberately keeps the synchronous Piper inference busy. The human has already interrupted this response, so all remaining speech work should stop. This cancellation audit deliberately keeps the synchronous Piper inference busy. The human has already interrupted this response, so all remaining speech work should stop. This cancellation audit deliberately keeps the synchronous Piper inference busy. The human has already interrupted this response, so all remaining speech work should stop.","voice":"en_US-lessac-medium"}'

probe_piper() {
    docker compose -f "$project_root/compose.yml" exec -T \
        -e PIPER_AUDIT_PAYLOAD="$piper_payload" agentrs sh -c '
            curl --silent --show-error --max-time 10 \
                --header "content-type: application/json" \
                --header "x-agentrs-session-id: cancellation-audit" \
                --header "x-agentrs-turn-id: cancellation-audit-turn" \
                --header "x-agentrs-job-id: tts:cancellation-audit-turn:1" \
                --data "$PIPER_AUDIT_PAYLOAD" \
                http://piper:8001/v1/audio/speech >/dev/null &
            request_pid=$!
            sleep 0.20
            curl --silent --show-error --max-time 5 \
                --output /tmp/piper-cancel-response.json \
                --write-out "%{time_total}" \
                --request DELETE \
                http://piper:8001/v1/jobs/tts:cancellation-audit-turn:1
            wait "$request_pid" 2>/dev/null || true
        '
}

probe_whisper() {
    docker compose -f "$project_root/compose.yml" exec -T \
        -e PIPER_AUDIT_PAYLOAD="$piper_payload" agentrs sh -c '
            curl --silent --show-error --fail --max-time 30 \
                --header "content-type: application/json" \
                --data "$PIPER_AUDIT_PAYLOAD" \
                http://test-piper:8001/v1/audio/speech \
                --output /tmp/whisper-cancellation-audit.wav
            curl --silent --show-error --max-time 120 \
                --header "x-agentrs-session-id: cancellation-audit" \
                --header "x-agentrs-turn-id: cancellation-audit-turn" \
                --header "x-agentrs-job-id: asr:cancellation-audit-turn" \
                --form "file=@/tmp/whisper-cancellation-audit.wav;type=audio/wav" \
                --form "model=whisper-1" \
                --form "response_format=json" \
                http://whisper:8082/inference >/dev/null &
            request_pid=$!
            sleep 0.20
            curl --silent --show-error --max-time 5 \
                --output /tmp/whisper-cancel-response.json \
                --write-out "%{time_total}" \
                --request DELETE \
                http://whisper:8082/v1/jobs/asr:cancellation-audit-turn
            wait "$request_pid" 2>/dev/null || true
        '
}

wait_for_whisper_pool() {
    for _attempt in $(seq 1 120); do
        health_json="$(docker compose -f "$project_root/compose.yml" exec -T agentrs \
            curl --silent --show-error --max-time 5 http://whisper:8082/health)"
        if printf '%s' "$health_json" | awk \
            '/"status":"ok"/ && /"ready_workers":2/ { found=1 } END { exit !found }'
        then
            printf '%s' "$health_json"
            return 0
        fi
        sleep 1
    done
    printf '%s' "$health_json"
    return 1
}

case "$mode" in
    piper-baseline|piper-gate)
        latency_seconds="$(probe_piper)"
        cancellation_json="$(docker compose -f "$project_root/compose.yml" exec -T agentrs \
            curl --silent --show-error --max-time 5 \
            http://piper:8001/v1/jobs/tts:cancellation-audit-turn:1)"
        sleep 1
        health_json="$(docker compose -f "$project_root/compose.yml" exec -T agentrs \
            curl --silent --show-error --max-time 5 http://piper:8001/health)"
        terminal_proven="$(printf '%s' "$cancellation_json" | awk \
            '/"state":"cancelled"/ && /"resource_reclaimed":true/ { print "true" }')"
        warm_pool_restored="$(printf '%s' "$health_json" | awk \
            '/"status":"ok"/ && /"ready_workers":2/ { print "true" }')"
        if awk -v actual="$latency_seconds" -v slo="$piper_slo_seconds" \
            -v terminal="$terminal_proven" -v warm="$warm_pool_restored" \
            'BEGIN { exit !(actual <= slo && terminal == "true" && warm == "true") }'
        then
            result="pass"
        else
            result="fail"
        fi
        printf 'service=piper event=cancellation_resource_probe outcome=%s cancel_after_ms=200 cancel_latency_seconds=%s slo_seconds=%s terminal=%s health=%s\n' \
            "$result" "$latency_seconds" "$piper_slo_seconds" "$cancellation_json" "$health_json"
        if [[ "$mode" == "piper-gate" && "$result" != "pass" ]]; then
            exit 1
        fi
        ;;
    whisper-baseline|whisper-gate)
        latency_seconds="$(probe_whisper)"
        cancellation_json="$(docker compose -f "$project_root/compose.yml" exec -T agentrs \
            curl --silent --show-error --max-time 5 \
            http://whisper:8082/v1/jobs/asr:cancellation-audit-turn)"
        health_json="$(wait_for_whisper_pool || true)"
        terminal_proven="$(printf '%s' "$cancellation_json" | awk \
            '/"state":"cancelled"/ && /"resource_reclaimed":true/ { print "true" }')"
        warm_pool_restored="$(printf '%s' "$health_json" | awk \
            '/"status":"ok"/ && /"ready_workers":2/ { print "true" }')"
        if awk -v actual="$latency_seconds" -v slo="$whisper_slo_seconds" \
            -v terminal="$terminal_proven" -v warm="$warm_pool_restored" \
            'BEGIN { exit !(actual <= slo && terminal == "true" && warm == "true") }'
        then
            result="pass"
        else
            result="fail"
        fi
        printf 'service=whisper event=cancellation_resource_probe outcome=%s cancel_after_ms=200 cancel_latency_seconds=%s slo_seconds=%s terminal=%s health=%s\n' \
            "$result" "$latency_seconds" "$whisper_slo_seconds" "$cancellation_json" "$health_json"
        if [[ "$mode" == "whisper-gate" && "$result" != "pass" ]]; then
            exit 1
        fi
        ;;
    *)
        echo "usage: $0 {piper-baseline|piper-gate|whisper-baseline|whisper-gate}" >&2
        exit 2
        ;;
esac
