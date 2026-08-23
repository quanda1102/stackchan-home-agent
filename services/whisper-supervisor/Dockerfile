FROM rust:1.88-bookworm AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
        libopus-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY services/piper-supervisor/src ./services/piper-supervisor/src
COPY services/whisper-supervisor/src ./services/whisper-supervisor/src
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --locked --release --bin whisper-supervisor \
    && cp /src/target/release/whisper-supervisor /tmp/whisper-supervisor

FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl libgomp1 libopus0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY services/whisper-supervisor/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=build /tmp/whisper-supervisor /usr/local/bin/whisper-supervisor
COPY services/whisper-supervisor/faster_whisper_worker.py /usr/local/bin/faster-whisper-worker
RUN chmod 0755 /usr/local/bin/faster-whisper-worker \
    && useradd --create-home --uid 10002 whisper
USER whisper
EXPOSE 8082
ENTRYPOINT ["whisper-supervisor"]
