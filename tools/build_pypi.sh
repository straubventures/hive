#!/bin/sh
# Build the `hivenet` PyPI package (core + worker, pinned to the production server). Output: dist/
set -e
cd "$(dirname "$0")/.."
SERVER=${HIVE_PUBLIC_URL:-https://thehivenet.web.app}
B=$(mktemp -d)
cp packaging/pypi/pyproject.toml packaging/pypi/README.md LICENSE "$B"/
cp -R core/hive_core worker/hive_worker "$B"/
find "$B" -name __pycache__ -prune -exec rm -rf {} +
curl -fsSL "$SERVER/dl/hive-src.tar.gz" | tar -xzO worker/hive_worker/pinned.json > "$B/hive_worker/pinned.json"
# the server's public key must match the one committed here, so PyPI can't silently get a different trust root
python3 -c "import json,sys; sys.exit(json.load(open('$B/hive_worker/pinned.json'))['server_pub'] != open('packaging/pypi/server_pub.txt').read().strip())" \
  || { echo "server key differs from packaging/pypi/server_pub.txt; refusing to build" >&2; exit 1; }
rm -rf dist && uv build --out-dir "$PWD/dist" "$B"
rm -rf "$B"
ls dist
