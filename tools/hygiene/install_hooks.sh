#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git config core.hooksPath .githooks
chmod +x .githooks/pre-commit
echo "install_hooks: core.hooksPath=$(git config --get core.hooksPath); .githooks/pre-commit is executable"
