FROM rust:1.88-bookworm AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
        libopus-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY services/piper-supervisor/src ./services/piper-supervisor/src
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --locked --release --bin piper-supervisor \
    && cp /src/target/release/piper-supervisor /tmp/piper-supervisor

FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl espeak-ng \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10003 piper
WORKDIR /app
COPY services/piper-supervisor/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=build /tmp/piper-supervisor /usr/local/bin/piper-supervisor
COPY services/piper-supervisor/piper_worker.py ./piper_worker.py
ENV PIPER_VOICES_DIR=/voices
ENV PIPER_WORKER_SCRIPT=/app/piper_worker.py
USER piper
EXPOSE 8001
ENTRYPOINT ["piper-supervisor"]
