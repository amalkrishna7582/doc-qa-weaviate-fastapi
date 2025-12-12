#!/usr/bin/env bash
set -euo pipefail

FILE=${1:-samples/sample_doc.pdf}
URL=${URL:-http://localhost:8000/ingest}

curl -v -F "files=@${FILE}" "${URL}"

