#!/bin/sh
set -eu

REPO="voiys/tiger-tla"
INSTALL_DIR="${TIGER_TLA_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${TIGER_TLA_VERSION:-latest}"

uname_s="$(uname -s)"
uname_m="$(uname -m)"

case "$uname_s" in
  Darwin) os="macos" ;;
  Linux)  os="linux-musl" ;;
  *)
    echo "error: unsupported OS '$uname_s' (use install.ps1 on Windows)" >&2
    exit 1
    ;;
esac

case "$uname_m" in
  arm64|aarch64) arch="aarch64" ;;
  x86_64|amd64)  arch="x86_64" ;;
  *)
    echo "error: unsupported CPU architecture '$uname_m'" >&2
    exit 1
    ;;
esac

ASSET="tiger-tla-${arch}-${os}"
ARCHIVE="${ASSET}.tar.gz"

if [ "$VERSION" = "latest" ]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading ${ARCHIVE} (${VERSION})..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMP_DIR}/${ARCHIVE}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

EXPECTED="$(awk -v f="$ARCHIVE" '$2 == f { print $1 }' "${TMP_DIR}/SHA256SUMS.txt")"
if [ -z "$EXPECTED" ]; then
  echo "error: ${ARCHIVE} not found in SHA256SUMS.txt" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "${TMP_DIR}/${ARCHIVE}" | awk '{ print $1 }')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL="$(shasum -a 256 "${TMP_DIR}/${ARCHIVE}" | awk '{ print $1 }')"
else
  echo "error: neither sha256sum nor shasum found to verify download" >&2
  exit 1
fi

if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "error: SHA-256 mismatch for ${ARCHIVE}" >&2
  echo "  expected: ${EXPECTED}" >&2
  echo "  actual:   ${ACTUAL}" >&2
  exit 1
fi
echo "SHA-256 verified."

tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "${TMP_DIR}"
if [ -f "${TMP_DIR}/${ASSET}/ttla" ]; then
  SRC_BIN="${TMP_DIR}/${ASSET}/ttla"
elif [ -f "${TMP_DIR}/${ASSET}/tiger-tla" ]; then
  SRC_BIN="${TMP_DIR}/${ASSET}/tiger-tla"
else
  echo "error: ttla binary not found in ${ARCHIVE}" >&2
  exit 1
fi
mkdir -p "${INSTALL_DIR}"
install -m 755 "${SRC_BIN}" "${INSTALL_DIR}/ttla"
ln -sf ttla "${INSTALL_DIR}/tiger-tla"

echo "Installed: ${INSTALL_DIR}/ttla (alias: ${INSTALL_DIR}/tiger-tla)"
"${INSTALL_DIR}/ttla" --version

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH to run 'ttla' from anywhere:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac
