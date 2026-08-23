# Cancellation architecture for conversational barge-in

## Scope and guarantee

Barge-in is a normal control path, not an exceptional error. When a person starts
speaking while StackChan is replying, listening must begin immediately and every
piece of work belonging to the superseded turn must converge to a terminal state.

The deployment boundary is:

- StackChan is the physical client.
- The LLM provider is external. Agentrs can close its stream and fence its output,
  but cannot promise that the provider stops compute or billing without a provider
  cancellation API.
- Agentrs, ASR, TTS, VAD, MCP processes and observability run in Docker containers.

"Cancelled" is only proven when all applicable conditions hold:

1. the turn is fenced so no stale text or audio can reach the device;
2. agent memory has committed the user input and interruption marker, but no
   partial assistant answer;
3. every local stage is `cancelled`, `completed` or `failed`, never orphaned;
4. queued work is removed;
5. active local inference has stopped and its worker resource is reclaimed within
   the stage cancellation SLO;
6. a cancellation audit event records acknowledgement and completion latency.

Cancelling a Rust future or dropping an HTTP response proves only conditions 1-2.
It does not by itself prove conditions 3-6.

## Target architecture

```mermaid
flowchart LR
    Device[StackChan] <-->|Xiaozhi WS: Opus + control| Gateway[agentrs gateway]
    Gateway --> Epoch[Turn coordinator + output epoch fence]
    Epoch -->|stream; best-effort close| LLM[External LLM provider]

    subgraph Docker[Docker network: agentrs stack]
        Gateway
        Epoch
        ASRG[Rust ASR supervisor]
        WhisperA[Faster-Whisper worker A]
        WhisperB[Faster-Whisper warm spare]
        TTSS[TTS supervisor]
        TTS1[Piper worker A]
        TTS2[Piper warm spare]
        VAD[Silero VAD]
        MCP[MCP service containers]
        OTEL[OpenTelemetry collector]
        Metrics[Prometheus + Grafana]
        Logs[Loki]

        ASRG --> WhisperA
        ASRG --> WhisperB
        TTSS --> TTS1
        TTSS --> TTS2
        Gateway --> ASRG
        Gateway --> TTSS
        Gateway <--> VAD
        Gateway <--> MCP
        Gateway --> OTEL
        ASRG --> OTEL
        TTSS --> OTEL
        VAD --> OTEL
        OTEL --> Metrics
        OTEL --> Logs
    end
```

The data plane carries audio/text. The cancellation control plane carries stable
client-generated `session_id`, `turn_id`, `stage`, `job_id`, `epoch` and
`traceparent` values. A stage job must be known before inference starts, so a
concurrent cancel request never has to wait for response headers to discover an
ID.

## Barge-in sequence

```mermaid
sequenceDiagram
    participant D as StackChan
    participant A as agentrs
    participant S as ASR/TTS supervisors
    participant W as inference worker

    D->>A: speech_start / listen.start
    A->>A: increment output epoch
    A->>A: purge queued Opus from older epoch
    A-->>D: tts.stop for superseded turn
    par local cancellation
        A->>A: cancel model/tool/stage futures
    and service cancellation
        A->>S: DELETE /v1/jobs/{job_id}
        S->>W: cooperative abort or terminate worker
        W-->>S: worker exited / inference aborted
        S-->>A: cancel completed + resource_reclaimed
    end
    A->>A: start listening immediately; do not wait for cleanup
```

Listening and cleanup run concurrently. Failure to meet the cleanup SLO raises an
operational alert, but must not delay microphone ingestion.

## Service semantics

### Agentrs gateway

- One monotonically increasing output epoch per device session.
- Every generated sentence and Opus packet carries the epoch internally. The
  single writer drops anything older than the current epoch.
- Bounded queues are purged on barge-in. Cancellation is idempotent.
- A turn registry tracks all stage job IDs and waits for terminal acknowledgements
  in a background reconciliation task.
- The external LLM stream is dropped immediately. Its late bytes are ignored. No
  claim is made about remote compute reclamation.

### ASR

The previous whisper.cpp server's connection-close callback was measured at about
18.7 seconds for a long request, so cooperative HTTP abort cannot satisfy frequent
barge-in. The deployed Rust supervisor therefore uses process isolation:

- it preserves Warble's multipart `POST /inference` contract and correlation
  headers;
- `GET/DELETE /v1/jobs/{job_id}` expose typed terminal evidence;
- each active request owns one preloaded Faster-Whisper child process;
- cancel kills and reaps that process before returning
  `state=cancelled, resource_reclaimed=true`;
- a second preloaded worker keeps capacity available while the killed slot reloads;
- admission and the terminal journal are bounded.

### TTS

The current Warble Piper shim cannot provide the guarantee. It calls
`voice.synthesize_wav` synchronously; disconnecting HTTP does not stop the ONNX
call. The replacement keeps the OpenAI-compatible endpoint but adds job control:

- supervisor owns `POST /v1/audio/speech` and `DELETE /v1/jobs/{job_id}`;
- inference runs only in child worker processes, never in the HTTP process;
- cancellation terminates the active worker, observes process exit, then reports
  `cancel_completed`;
- a preloaded warm spare accepts the next sentence immediately while the
  supervisor replenishes the pool;
- queues are bounded and cancelled queued jobs are removed without entering a
  worker;
- worker generation numbers prevent a late IPC result from a replaced worker
  satisfying a newer job.

Process isolation is intentional: Python task cancellation and threads cannot
safely interrupt a synchronous ONNX Runtime call. The cost is roughly one extra
loaded Piper model for the warm spare.

### VAD

VAD is a session-scoped streaming service, not a turn-scoped long inference.
Reset closes the previous WebSocket, clears buffered PCM and iterator state, then
opens a new generation. Events carry the generation internally so late
`speech_end` from an older stream is discarded. Its cancellation SLO is bounded
WebSocket close/reset latency, not worker termination.

### Fake StackChan

Typed text currently uses the same Piper endpoint to synthesize *user* speech.
That creates contention that a physical human/StackChan never creates. Stress
tests must use prerecorded Opus/WAV fixtures or a separate test-input TTS
container. Backend TTS capacity must not be consumed to generate its own test
input.

## Job state model and protocol

```text
queued -> running -> completed
   |         |  \
   |         |   -> failed
   |         -> cancelling -> cancelled
   -> cancelled
```

Required rules:

- terminal states are immutable;
- duplicate cancel returns the existing terminal result;
- completion racing with cancel resolves exactly once;
- `cancel_accepted` is not `cancel_completed`;
- supervisors retain a short, bounded terminal-job journal for reconciliation;
- no unbounded retry: a worker that misses its grace period is killed and counted.

Suggested control response:

```json
{
  "job_id": "tts:<turn-id>:<sentence-index>",
  "state": "cancelled",
  "resource_reclaimed": true,
  "cancel_latency_ms": 42,
  "worker_generation": 7
}
```

## Observability contract

All services log JSON to stdout with:

```text
timestamp, level, service, instance, component, event, outcome,
session_id, turn_id, job_id, epoch, trace_id, duration_ms,
input_bytes/input_samples/input_chars, output_bytes/output_samples
```

Do not log raw microphone audio, transcripts, prompts or model replies by default.

Minimum metrics:

- `voice_jobs_in_flight{service,stage}`
- `voice_jobs_queued{service,stage}`
- `voice_jobs_total{service,stage,outcome}`
- `voice_cancel_requested_total{stage,reason}`
- `voice_cancel_latency_seconds{stage}` histogram
- `voice_cancel_slo_missed_total{stage}`
- `voice_orphan_jobs` gauge (must remain zero)
- `voice_stale_output_dropped_total{kind}`
- `voice_worker_restarts_total{service,reason}`
- `voice_worker_rss_bytes` and CPU utilization
- HTTP/WS request latency and error counters

Health endpoints distinguish:

- liveness: supervisor event loop responds;
- readiness: at least one loaded worker can accept a job;
- degraded: warm-spare capacity is missing, cancellation still works;
- dependency health: informative only, never a substitute for job metrics.

Alert conditions include any orphan job, stale output after cancellation,
cancellation SLO misses, repeated worker replacement, queue saturation and no
ready TTS worker.

## Audit and proof plan

Current baseline classification:

| Component | Output/state cancellation | Local resource reclamation | Status before P11 |
|---|---|---|---|
| Agentrs turn/memory | Cancellation token, transactional memory and output fencing | Rust futures drop promptly | Implemented; add metrics and reconciliation |
| External LLM | Stream is dropped and late output is fenced | Provider compute/billing is unknowable | Best effort by boundary |
| Whisper ASR | Output fenced plus explicit job DELETE | Rust supervisor kills/reaps isolated worker before ACK | Implemented in P11.3 |
| Piper TTS | HTTP body is dropped and stale audio is fenced | Synchronous ONNX call continues | Fails hard-cancel requirement |
| Silero VAD | WebSocket close/reset and per-stream token | Fixed 512-sample inference finishes quickly | Must add generation fence and measure reset SLO |
| MCP | Rust SDK sends cancellation where supported | Depends on each local MCP server | Audit each configured container |

### A. Instrument before changing behavior

1. Add job/turn/epoch IDs across agentrs and all local service requests.
2. Add stage lifecycle logs, metrics and `/v1/jobs/{job_id}` inspection.
3. Capture a baseline under normal turns and repeated barge-in.

Implementation status (2026-08-12): step 1 is complete for agentrs → ASR/TTS
HTTP requests. Turn cancellation and audio epoch transitions now emit structured
lifecycle events, and old-epoch audio is covered by an invariant test. These
client-side events report `resource_reclaimed=false` until the service control
plane acknowledges a terminal job. The service job registry, metrics and
resource baseline in steps 2-3 remain open; therefore P11.1 is not yet complete.

The reproducible Piper baseline is:

```bash
scripts/audit-cancellation.sh piper-baseline
```

It cancels the HTTP client at 200 ms, then measures how long the same service
event loop takes to answer `/docs`. On the pinned Warble Piper image the first
measurement was 1.234 seconds, exceeding the 250 ms cancellation SLO and proving
that synchronous inference continued after disconnect. `piper-gate` exits
non-zero on the same violation and becomes the P11.2 acceptance gate.

Whisper Docker baseline on the same date used a 26.5-second utterance and
cancelled the client after 200 ms. The previous whisper.cpp server did eventually
log `client disconnected, aborted processing`, so its cooperative callback is
real. However, timestamps show processing started at `07:40:13.453` and the
abort was not observed until `07:40:32.150`: about 18.7 seconds. A second queued
request showed the same coarse abort point. This exceeds the 500 ms ASR SLO by
orders of magnitude. The current image therefore needs either finer-grained
upstream abort checks proven by benchmark, or the process-isolation fallback;
an HTTP job gateway alone cannot make this deployment safe for frequent barge-in.

### B. Prove current services

1. ASR: submit long audio, cancel during encode and decode, verify Whisper logs
   abort, active gauge reaches zero and CPU returns to idle within the SLO.
2. TTS: demonstrate that the current shim fails resource reclamation after HTTP
   disconnect. Keep this as a red test defining the replacement requirement.
3. VAD: reset while feeding PCM; prove old WebSocket closes, buffers clear and no
   old-generation event reaches agentrs.
4. Gateway: cancel during ASR, planning, tool call, TTS inference and Opus pacing;
   prove memory and output fencing at every boundary.

### C. Implement supervisors

1. Build an ASR job gateway around process-owned worker cancellation.
2. Build Piper process supervisor with active + warm-spare workers.
3. Add explicit cancel fan-out and background reconciliation in agentrs.
4. Containerize agentrs, ASR, TTS, VAD and MCP services in one Compose stack.
5. Add an optional observability Compose profile.

### D. Acceptance stress tests

- 100 sequential turns with a random cancel point in every stage;
- rapid 10 Hz abort storm against one session;
- two sessions cancelling independently;
- cancel/completion race at response headers and final audio packet;
- kill active TTS worker, supervisor and agentrs independently;
- disconnect StackChan mid-turn;
- queue saturation with bounded rejection;
- verify zero stale audio, zero orphan jobs and stable RSS after recovery;
- restart the stack and verify no job is incorrectly resurrected.

Initial SLO targets to validate, then tune from measurements:

- output epoch fence and queue purge: under 10 ms;
- cancel accepted by a local supervisor: under 50 ms p99;
- Piper worker terminated/resource reclaimed: under 250 ms p99;
- Whisper cooperative inference stopped: under 500 ms p99;
- VAD reset ready for new generation: under 100 ms p99;
- no audio packet from an old epoch after `tts.stop`.

## Delivery slices

1. **P11.1 — observability and red tests:** IDs, job registry, metrics, current
   cancellation measurements; no service rewrite.
2. **P11.2 — cancellable TTS:** supervisor, process workers, warm spare and hard
   cancellation acceptance suite.
3. **P11.3 — ASR control plane:** explicit jobs and hard-cancellable isolated
   Faster-Whisper workers with a warm pool.
4. **P11.4 — full Docker boundary:** agentrs + ASR + TTS + VAD + MCP; LLM remains
   external; no host voice process.
5. **P11.5 — operational stack:** OpenTelemetry, Prometheus/Grafana/Loki,
   dashboards, alerts and soak tests.

No phase may claim complete cancellation based solely on a cancelled Rust future
or an HTTP client error. Completion requires the service-side terminal event and
resource-reclamation evidence.

### P11.2 implementation (2026-08-12)

The production control plane is a dedicated Rust/Axum binary. Two Python worker
processes preload `piper-tts`; Python has no HTTP server, queue or job state.
The Rust supervisor owns worker PIDs and stdio, typed job transitions, a bounded
admission queue, a bounded terminal journal and warm-pool replenishment. Killing
a worker also removes any partial temporary WAV before the job becomes terminal.

Agentrs now sends `DELETE /v1/jobs/{job_id}` when its TTS future is cancelled and
waits for `state=cancelled` plus `resource_reclaimed=true`. The Docker acceptance
gate measured explicit cancellation acknowledgement at 59–67 ms, compared with
1.18–1.23 seconds of continued event-loop blocking in the original shim. It also
requires two ready workers to be restored after one second.

The deployed Rust implementation reduced measured worker kill/reap to 3–6 ms and
HTTP acknowledgement to 10–18 ms. Tests cover stable terminal serialization,
active cancellation, bounded queue rejection, simultaneous worker replacement
and restoration of the full warm pool. Agentrs invokes the cancellation control
method outside the synthesis future, preventing its outer cancellation `select!`
from accidentally dropping the cleanup request. P11.2 is complete; metrics and
long soak alerts remain scoped to P11.1/P11.5.

### P11.3 implementation (2026-08-12)

The Rust/Axum Whisper supervisor owns the public `/inference` endpoint, job
registry, bounded admission, worker PIDs and replacement lifecycle. It launches
two Faster-Whisper workers on loopback-only internal ports; the public multipart
response contract is unchanged. Agentrs invokes the
ASR cancellation control plane outside the transcribe future, so dropping the
data-plane request cannot drop cleanup.

`scripts/audit-cancellation.sh whisper-gate` synthesizes a long input fixture,
cancels active inference after 200 ms, verifies the terminal job, then waits for
the full 2/2 pool. Repeated Docker gates acknowledged cancellation in 14–46 ms,
with worker kill/reap recorded at 12–45 ms, against the 500 ms SLO. The replacement
worker restored health to 2/2. A process-level Rust test independently asserts
that ACK follows child exit and that the pool is replenished. The deployed
two-medium-model pool uses about 3.3 GiB RSS; worker count remains configurable.
