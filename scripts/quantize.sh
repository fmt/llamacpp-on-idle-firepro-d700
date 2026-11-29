#!/usr/bin/env bash
# Requantize the output layer of a Q4_0 GGUF to Q4_0 so it can use the repacked kernel.
# Usage: scripts/quantize.sh IN.gguf OUT.gguf
set -euo pipefail

if [ $# -ne 2 ]; then
  echo "usage: $0 IN.gguf OUT.gguf" >&2
  exit 1
fi

B=${B:-$HOME/llama.cpp/build-metal/bin}
exec "$B/llama-quantize" --allow-requantize --output-tensor-type q4_0 "$1" "$2" Q4_0 6
