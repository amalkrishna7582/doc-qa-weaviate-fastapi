#!/usr/bin/env bash
set -euo pipefail

QUESTION=${1:-"What is this project?"}
URL=${URL:-http://localhost:8000/ask}

curl -s -X POST "${URL}" \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"${QUESTION}\",\"top_k\":4,\"use_hyde\":false}" | jq .

