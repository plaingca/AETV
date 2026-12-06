#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [ ! -x .venv/bin/aetv-bbfm-station ]; then
    printf 'Run ./install-bbfm.sh first.\n' >&2
    exit 1
fi
exec .venv/bin/aetv-bbfm-station "$@"
