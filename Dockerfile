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
    cargo build --locked --release --bin agentrs \
    && cp /src/target/release/agentrs /tmp/agentrs

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl libopus0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 agentrs
COPY --from=build /tmp/agentrs /usr/local/bin/agentrs
USER agentrs
WORKDIR /workspace
EXPOSE 8000 8003
ENTRYPOINT ["agentrs"]
