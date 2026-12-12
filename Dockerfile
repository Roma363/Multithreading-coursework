# Stage 1: Build C++20 search_server and search CLI
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libboost-dev \
    libboost-system-dev \
    nlohmann-json3-dev \
    libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY CMakeLists.txt ./
COPY include ./include
COPY src ./src

RUN cmake -B /build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    && cmake --build /build -j"$(nproc)" --target search_server search

# Stage 2: Minimal runtime image
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    libboost-system1.83.0 \
    libcurl4t64 \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /build/search_server /app/search_server
COPY --from=builder /build/search /app/search
COPY web /app/web
COPY data/sample /app/data/sample

ENV PORT=8080 \
    DATA_DIR=/app/data/sample \
    WEB_DIR=/app/web \
    INDEX_THREADS=4 \
    SERVER_THREADS=16 \
    OLLAMA_URL=http://ollama:11434 \
    OLLAMA_MODEL=qwen2.5:0.5b \
    OLLAMA_TIMEOUT_MS=15000

EXPOSE 8080

CMD ["/app/search_server"]
