#!/usr/bin/env bash
# install.sh - Install and initialize the N473N AI Money Mule Detection system.
#
# This script:
#   1. Verifies Python 3.11+ is available.
#   2. Creates a virtual environment (.venv).
#   3. Installs the package and development dependencies.
#   4. Generates a synthetic dataset.
#   5. Trains/calibrates the mule-risk model.
#   6. Runs an end-to-end demo (scoring + mock LLM investigation).
#
# Usage:
#   bash install.sh            # full install + data + model + demo
#   bash install.sh --no-demo  # install only (skip demo run)
#
# Set OPENAI_API_KEY in .env to use a real LLM; otherwise the deterministic
# mock/fallback investigator is used.

set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"
DEMO_MODE="${1:-demo}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Colors for output.
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RESET='\033[0m'

log()  { printf '%b[INFO]%b %s\n' "$BLUE" "$RESET" "$*"; }
warn() { printf '%b[WARN]%b %s\n' "$YELLOW" "$RESET" "$*"; }
err()  { printf '%b[ERROR]%b %s\n' "$RED" "$RESET" "$*" >&2; }

# -----------------------------------------------------------------------------
# Prerequisite checks
# -----------------------------------------------------------------------------
if [ -z "${PYTHON:-}" ] && {
    ! command -v "$PYTHON_BIN" >/dev/null 2>&1 ||
    ! "$PYTHON_BIN" -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1
}; then
    PYTHON_BIN=""
    while IFS= read -r candidate; do
        if "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1; then
            PYTHON_BIN="$candidate"
            break
        fi
    done < <(compgen -c | grep -E '^python3\.[0-9]+$' | sort -Vr)

    if [ -z "$PYTHON_BIN" ]; then
        err "Python 3.11+ not found. Install it or set PYTHON to its interpreter path."
        exit 1
    fi
    log "Using compatible interpreter '$PYTHON_BIN' instead of the default python3."
fi

command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
    err "Python interpreter '$PYTHON_BIN' not found. Install Python 3.11+ and retry."
    exit 1
}

PY_VERSION=$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PY_MAJOR="${PY_VERSION%%.*}"
PY_MINOR="${PY_VERSION#*.}"
PY_MINOR="${PY_MINOR%%.*}"

if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 11 ]; }; then
    err "Python $PY_VERSION detected; Python 3.11+ is required."
    exit 1
fi

log "Python $PY_VERSION detected (requires 3.11+)"

command -v pip >/dev/null 2>&1 || "$PYTHON_BIN" -m pip --version >/dev/null 2>&1 || {
    err "pip is not available for $PYTHON_BIN."
    exit 1
}

# -----------------------------------------------------------------------------
# Virtual environment
# -----------------------------------------------------------------------------
VENV_DIR="$PROJECT_ROOT/.venv"

if [ ! -x "$VENV_DIR/bin/python" ]; then
    log "Creating virtual environment at $VENV_DIR ..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
else
    log "Virtual environment already exists at $VENV_DIR."
fi

# shellcheck disable=SC1090
# shellcheck source=/dev/null
. "$VENV_DIR/bin/activate"

# Upgrade pip/build tooling inside the venv.
log "Upgrading pip, setuptools, and wheel ..."
python -m pip install --quiet --upgrade pip setuptools wheel

# -----------------------------------------------------------------------------
# Install package + dev dependencies
# -----------------------------------------------------------------------------
log "Installing N473N package and development dependencies ..."
python -m pip install -e ".[dev]"

# -----------------------------------------------------------------------------
# Environment file
# -----------------------------------------------------------------------------
ENV_FILE="$PROJECT_ROOT/.env"
if [ ! -f "$ENV_FILE" ]; then
    if [ -f "$PROJECT_ROOT/.env.example" ]; then
        log "Creating .env from .env.example ..."
        cp "$PROJECT_ROOT/.env.example" "$ENV_FILE"
    else
        log "No .env.example found; creating a minimal .env ..."
        cat > "$ENV_FILE" <<EOF
# N473N environment configuration
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
MULE_DATA_DIR=data
MULE_ARTIFACTS_DIR=artifacts
EOF
    fi
else
    log ".env already exists; leaving it unchanged."
fi

# -----------------------------------------------------------------------------
# Generate synthetic dataset
# -----------------------------------------------------------------------------
log "Generating synthetic dataset ..."
python scripts/generate_data.py --force

# -----------------------------------------------------------------------------
# Train and calibrate model
# -----------------------------------------------------------------------------
log "Training and calibrating the mule-risk model ..."
python scripts/train_model.py --regenerate

# -----------------------------------------------------------------------------
# End-to-end demo (optional)
# -----------------------------------------------------------------------------
if [ "$DEMO_MODE" = "demo" ]; then
    log "Running end-to-end demo ..."
    python scripts/run_demo.py
else
    log "Demo skipped (${DEMO_MODE} mode)."
fi

# -----------------------------------------------------------------------------
# Done
# -----------------------------------------------------------------------------
log "Installation complete."
echo
echo "Next steps:"
echo "  1. Activate the shell:        source .venv/bin/activate"
echo "  2. Edit .env (optional):      set OPENAI_API_KEY for real LLM reports"
echo "  3. Start the API:             uvicorn n473n.api.app:app --reload --port 8000"
echo "  4. Start the dashboard:       streamlit run src/n473n/ui/app.py"
echo "  5. Run tests:                 pytest"
echo "  6. Lint/type check:           ruff check .  &&  mypy src/n473n"
echo
echo "API docs: http://localhost:8000/docs"
echo "Dashboard: http://localhost:8501"
echo
