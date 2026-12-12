#!/bin/sh
# Hive installer. Installs into ~/.hive (nothing outside your home folder, no sudo)
# and adds a `hive` command. Read it first if you like.
set -eu
SERVER="__SERVER__"
SRC_SHA="__SHA__"
HOME_DIR="${HIVE_HOME:-$HOME/.hive}"
BIN_DIR="$HOME/.local/bin"

say() { printf '\033[1m%s\033[0m\n' "$*"; }
fail() { printf 'Hive install stopped: %s\n' "$*" >&2; exit 1; }

PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3.14 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then PY="$c"; break; fi
done
[ -n "$PY" ] || fail "Hive needs Python 3.10 or newer. Get it from https://www.python.org/downloads/ (or 'brew install python'), then run this again."

say "Installing Hive into $HOME_DIR (using $($PY --version))"
mkdir -p "$HOME_DIR" && chmod 700 "$HOME_DIR"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

say "Downloading the worker from $SERVER"
curl -fsSL "$SERVER/dl/hive-src.tar.gz" -o "$TMP/hive-src.tar.gz" || fail "couldn't download the worker"
if command -v shasum >/dev/null 2>&1; then GOT="$(shasum -a 256 "$TMP/hive-src.tar.gz" | cut -d' ' -f1)"; else GOT="$(sha256sum "$TMP/hive-src.tar.gz" | cut -d' ' -f1)"; fi
[ "$GOT" = "$SRC_SHA" ] || fail "the download didn't match its published fingerprint; nothing was installed"
mkdir -p "$TMP/src" && tar -xzf "$TMP/hive-src.tar.gz" -C "$TMP/src"

[ -x "$HOME_DIR/venv/bin/python" ] || "$PY" -m venv "$HOME_DIR/venv" || fail "couldn't create a Python environment"
say "Installing (PyTorch is large; the first install can take a few minutes)"
"$HOME_DIR/venv/bin/python" -m pip install --quiet --upgrade pip >/dev/null 2>&1 || true
"$HOME_DIR/venv/bin/python" -m pip install --quiet "$TMP/src/core" "$TMP/src/worker" || fail "pip install failed (see above)"

echo "$SRC_SHA" > "$HOME_DIR/installed_sha"
mkdir -p "$BIN_DIR"
ln -sf "$HOME_DIR/venv/bin/hive" "$BIN_DIR/hive"
if [ -n "${HIVE_REF:-}" ]; then "$HOME_DIR/venv/bin/hive" --ref "$HIVE_REF" --setup-only >/dev/null 2>&1 || true; fi

say "Hive is installed."
case ":$PATH:" in
  *":$BIN_DIR:"*) echo "Start it any time with:  hive" ;;
  *) echo "Start it with:  $BIN_DIR/hive"
     echo "(Add $BIN_DIR to your PATH to type just 'hive'.)" ;;
esac
echo "It opens a control panel in your browser where you choose how much of your computer to share."
echo "Uninstall: rm -rf $HOME_DIR $BIN_DIR/hive"
