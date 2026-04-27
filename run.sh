#!/usr/bin/env bash
# voice — start script
# usage: ./run.sh
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -d ".venv" ]]; then
  echo "› creating venv"
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

if ! python -c "import fastapi" 2>/dev/null; then
  echo "› installing dependencies"
  pip install --upgrade pip >/dev/null
  pip install -r requirements.txt
fi

if [[ ! -f ".env" ]]; then
  cp .env.example .env
  echo "› created .env from .env.example — edit it before running again"
  exit 1
fi

# shellcheck disable=SC1091
set -a; source .env; set +a

PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"

echo "› voice running on http://${HOST}:${PORT}"
exec python -m backend.main
