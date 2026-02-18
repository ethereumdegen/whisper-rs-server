# Stage 1: Build the Rust binary
FROM rust:1.88-slim AS builder

RUN apt-get update && apt-get install -y \
    pkg-config libssl-dev cmake g++ make git libclang-dev clang \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY Cargo.toml Cargo.lock* ./
COPY src/ src/

RUN cargo build --release

# Stage 2: Runtime
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y \
    ca-certificates libssl3 ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

# Download whisper model at build time
RUN mkdir -p /app/models && \
    curl -L -o /app/models/ggml-base.en.bin \
    https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin

COPY --from=builder /app/target/release/whisper-server /usr/local/bin/whisper-server

WORKDIR /app
ENV RUST_LOG=info
ENV WHISPER_MODEL_PATH=/app/models/ggml-base.en.bin
ENV PORT=9000

EXPOSE 9000

CMD ["whisper-server"]
