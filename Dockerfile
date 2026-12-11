# Multi-stage build for open-brain Rust server
# Stage 1: Build
# trixie for both stages: the onnxruntime that ort downloads needs glibc >= 2.38 (bookworm has 2.36)
FROM rust:1-trixie AS builder

WORKDIR /app

# Install build deps
RUN apt-get update && apt-get install -y \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Cache dependencies layer — dummy src to compile deps first (bust: 2026-03-03)
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src/bin && \
    echo "fn main() {}" > src/main.rs && \
    echo "fn main() {}" > src/bin/migrate.rs && \
    echo "fn main() {}" > src/bin/reindex.rs && \
    cargo build --release 2>/dev/null || true && \
    rm -rf src

# Build actual source
COPY src ./src
RUN touch src/main.rs src/bin/migrate.rs src/bin/reindex.rs && \
    cargo build --release --bin open-brain --bin reindex

# Stage 2: Runtime (minimal)
FROM debian:trixie-slim

RUN apt-get update && apt-get install -y \
    ca-certificates \
    libssl3t64 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/target/release/open-brain .
COPY --from=builder /app/target/release/reindex .

ENV RUST_LOG=info
ENV PORT=3737

EXPOSE 3737

CMD ["./open-brain"]
