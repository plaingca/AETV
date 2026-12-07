#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
backend=onnxruntime
case "${1:-}" in
  "") ;;
  --cuda) backend='onnxruntime-gpu[cuda,cudnn]' ;;
  *) printf 'Usage: %s [--cuda]\n' "$0" >&2; exit 2 ;;
esac
python3 -m venv .venv
wheel=(aetv-*.whl)
.venv/bin/python -m pip uninstall -y onnxruntime onnxruntime-gpu >/dev/null
# Station kits can carry a newer build of the same AETV wheel version.
.venv/bin/python -m pip install --force-reinstall --no-deps "${wheel[0]}"
.venv/bin/python -m pip install "${wheel[0]}[station]" "$backend>=1.20,<1.24"
printf 'Setup complete. Run ./start-bbfm.sh\n'
