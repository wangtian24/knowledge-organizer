#!/usr/bin/env bash
# Install knowledge-organizer: create venv, install deps, symlink scripts to ~/scripts.
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
KNOWLEDGE_ROOT="${KNOWLEDGE_ROOT:-$HOME/knowledge}"
SCRIPTS_DIR="$HOME/scripts"
VENV="$REPO/.venv"

echo "─ knowledge-organizer install ─"
echo "  repo:           $REPO"
echo "  knowledge root: $KNOWLEDGE_ROOT"
echo "  scripts dir:    $SCRIPTS_DIR"

# 1. Pick a Python 3.12
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for candidate in python3.12 /opt/homebrew/bin/python3.12 /usr/bin/python3.12; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PY="$candidate"; break
    fi
  done
fi
if [ -z "$PY" ]; then
  echo "ERROR: python3.12 not found. Set PYTHON=/path/to/python or install python 3.12."
  exit 1
fi
echo "  python:         $PY ($($PY --version))"

# 2. Create venv and install (avoids poetry/conda env-mixing issues)
if [ ! -d "$VENV" ]; then
  "$PY" -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -e "$REPO"

# 3. Knowledge data tree
mkdir -p "$KNOWLEDGE_ROOT"/{papers,meta,notes,index,logs,models}

# 4. Symlink CLI scripts to ~/scripts
mkdir -p "$SCRIPTS_DIR"
for name in knowledge get-paper find-paper knowledge-ctl; do
  src="$REPO/scripts/$name"
  dst="$SCRIPTS_DIR/$name"
  chmod +x "$src"
  ln -sfn "$src" "$dst"
  echo "  symlinked $dst → $src"
done

# 5. PATH hint
if ! echo "$PATH" | tr ':' '\n' | grep -qx "$SCRIPTS_DIR"; then
  echo ""
  echo "ℹ  Add to your shell profile (~/.zshrc or ~/.bashrc):"
  echo "     export PATH=\"\$HOME/scripts:\$PATH\""
fi

echo ""
echo "✓ Install done."
echo ""
echo "Try:"
echo "  get-paper 2604.15034"
echo "  find-paper 'self-evolving agents'"
echo "  knowledge-ctl start          # launches the web UI at http://127.0.0.1:8765"
