#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
python3 "$ROOT/scripts/check_docs.py"
(cd "$ROOT/backend" && uv run pytest && uv run pytest ../tests && uv run ruff check . && uv run ruff format --check . && uv run mypy src)
(cd "$ROOT/backend" && uv run python -m fpl_app.agent.cli --demo)
