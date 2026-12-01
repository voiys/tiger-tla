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
RUN mkdir -p /src/zig-out/lib \
 && zig build-lib -OReleaseSafe -lc -fPIC -fcompiler-rt --name tiger_tla --cache-dir /tmp/zig-stitch-cache --dep tiger_tla -Mroot=src/c_api.zig -Mtiger_tla=src/root.zig -femit-bin=/src/zig-out/lib/libtiger_tla.a
