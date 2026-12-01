ARG STITCH_BASE
FROM ${STITCH_BASE}
ARG TARGETARCH
RUN apt-get update && apt-get install -y --no-install-recommends curl xz-utils ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN ZIG_ARCH=$([ "$TARGETARCH" = "arm64" ] && echo "aarch64" || echo "x86_64") \
 && curl -fsSL "https://ziglang.org/download/0.16.0/zig-${ZIG_ARCH}-linux-0.16.0.tar.xz" -o /tmp/zig.tar.xz \
 && tar -xf /tmp/zig.tar.xz -C /opt \
 && ln -s /opt/zig-${ZIG_ARCH}-linux-0.16.0/zig /usr/local/bin/zig \
 && rm -f /tmp/zig.tar.xz
COPY --from=source . /src
WORKDIR /src
RUN zig build -Doptimize=ReleaseSafe --cache-dir /tmp/zig-stitch-cache
