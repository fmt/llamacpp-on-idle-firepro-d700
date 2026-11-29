#!/usr/bin/env bash
# Launch llama.cpp on one FirePro D700 with the Metal patches applied.
# Usage: scripts/launch.sh chat|serve|bench
# Only bench was run during testing (via llama-bench). chat and serve use the same flags and were not run.
set -euo pipefail

B=${B:-$HOME/llama.cpp/build-metal/bin}
M=${M:-$HOME/ai_models/qwen2.5-coder-7b-instruct-q4_0-out4.gguf}
export GGML_METAL_GPU_INDEX=${GGML_METAL_GPU_INDEX:-1}
export GGML_METAL_Q4REPACK=1
CTX=${CTX:-4096}

COMMON=(-m "$M" -ngl 99 -t 6 -c "$CTX" -ub 32 -b 32 -fa off -lm none)

case "${1:-}" in
  chat)  exec "$B/llama-cli" "${COMMON[@]}" ;;
  serve) exec "$B/llama-server" "${COMMON[@]}" --port 8080 ;;
  bench) exec "$B/llama-bench" -m "$M" -ngl 99 -t 6 -ub 32 -b 32 -fa 0 -lm none -p 64 -n 64 -r 2 ;;
  *) echo "usage: $0 chat|serve|bench" >&2; exit 1 ;;
esac
