#!/bin/bash
# Run imgfx, first creating or updating .venv when pyproject.toml has changed.
#
#   ./run.sh                      open the app (restores the last session)
#   ./run.sh pipeline.imgfx       open a pipeline file
#   ./run.sh --help               the app's own options
#   ./run.sh render a.imgfx out.exr   render without the GUI
#
# `make install` links it into ~/.local/bin as `imgfx`, so it runs from anywhere.
#
# Every argument is passed to the app unchanged.
# IMGFX_EXTRAS picks the optional extras to install (default "algos,ml,dev"; e.g.
# IMGFX_EXTRAS=algos,dev skips PyTorch). IMGFX_SETUP_ONLY=1 sets up .venv and exits.

set -u

# Find the project folder, following the link when run as ~/.local/bin/imgfx
# (see `make install`). The working directory is left alone, so relative
# paths in the arguments, including files not written yet, mean what they say.
SELF="$0"
while [ -L "$SELF" ]; do
    LINK="$(readlink "$SELF")"
    case "$LINK" in
        /*) SELF="$LINK" ;;
        *)  SELF="$(dirname "$SELF")/$LINK" ;;
    esac
done
PROJECT_DIR="$(cd "$(dirname "$SELF")" && pwd)" || exit 1

VENV_DIR="$PROJECT_DIR/.venv"
VENV_STAMP="$VENV_DIR/.pyproject.sha256"
EXTRAS="${IMGFX_EXTRAS:-algos,ml,dev}"

# Python 3.11 or newer: the newest Homebrew one, else python3 on the PATH.
find_python() {
    for p in /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 \
             python3.13 python3.12 python3.11 python3; do
        if command -v "$p" >/dev/null 2>&1 && \
           "$p" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
            echo "$p"
            return 0
        fi
    done
    return 1
}

NEED_INSTALL=0
if [ ! -x "$VENV_DIR/bin/python" ] || \
   ! "$VENV_DIR/bin/python" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
    PYTHON_BIN="$(find_python)" || {
        echo "[imgfx] Python 3.11 or newer was not found. Install it, e.g. brew install python@3.13." >&2
        exit 1
    }
    echo "[imgfx] Creating $VENV_DIR with $PYTHON_BIN..."
    rm -rf "$VENV_DIR"
    "$PYTHON_BIN" -m venv "$VENV_DIR" || exit 1
    NEED_INSTALL=1
fi

# The dependencies are in pyproject.toml; reinstall when it or the extras change.
CURRENT_HASH="$( (cat "$PROJECT_DIR/pyproject.toml"; echo "extras=$EXTRAS") | shasum -a 256 | awk '{print $1}')"
if [ ! -f "$VENV_STAMP" ] || [ "$(cat "$VENV_STAMP")" != "$CURRENT_HASH" ]; then
    [ "$NEED_INSTALL" -eq 1 ] || echo "[imgfx] pyproject.toml or the extras changed since $VENV_DIR was set up."
    NEED_INSTALL=1
fi

if [ "$NEED_INSTALL" -eq 1 ]; then
    echo "[imgfx] Installing imgfx with extras [$EXTRAS]..."
    "$VENV_DIR/bin/python" -m pip install --quiet --upgrade pip && \
    "$VENV_DIR/bin/python" -m pip install --quiet -e "$PROJECT_DIR[$EXTRAS]" || {
        echo "[imgfx] Installing the dependencies failed; $VENV_DIR is left as it is." >&2
        exit 1
    }
    echo "$CURRENT_HASH" > "$VENV_STAMP"
    echo "[imgfx] Setup complete."
fi

if [ -n "${IMGFX_SETUP_ONLY:-}" ]; then
    exit 0
fi

exec "$VENV_DIR/bin/imgfx" "$@"
