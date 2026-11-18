#!/bin/bash
# CPU demonstration only. The same private token file is used by the app client.
set -euo pipefail
: "${LOCAL_ROUTER_TOKEN_FILE:?Set the absolute path of the existing private router token file}"
if [[ "$LOCAL_ROUTER_TOKEN_FILE" != /* || ! -f "$LOCAL_ROUTER_TOKEN_FILE" || ! -r "$LOCAL_ROUTER_TOKEN_FILE" || ! -s "$LOCAL_ROUTER_TOKEN_FILE" ]]; then
  echo "Router token file must be an existing readable, nonempty file with an absolute path." >&2
  exit 1
fi
cd "${LOCAL_ROUTER_HOME:-$HOME/.hnue-router}"
export LD_LIBRARY_PATH="$PWD/bin:${LD_LIBRARY_PATH:-}"
# Same build as the GPU server: merged Qwen3-8B router v3, no runtime adapter.
exec bin/llama-server -m model-v3/hnue-router-v3-epoch2-merged-Q4_K_M.gguf \
  --api-key-file "$LOCAL_ROUTER_TOKEN_FILE" \
  --alias hnue-router-v3-merged --jinja --no-webui --no-slots \
  --host "${LOCAL_ROUTER_BIND:-172.19.0.1}" --port 18749 -c 8192 -np 1 -t "${LOCAL_ROUTER_THREADS:-6}"
