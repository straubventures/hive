# Hive

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-straubventures-hive-f180ed8e/badge.svg)](https://www.tensorblock.co/mcp/servers/github-straubventures-hive-f180ed8e)

A volunteer network that trains small, open research models. People lend their computer's
spare time (with the app, or just a browser tab), earn credits for accepted work, and spend
credits to train a model of their own. Everything is public: the registry, the ledger, every
model's purpose and progress. Members are anonymous post-quantum keys (ML-DSA-65 + Ed25519).

- `core/` shared, audited code: the only two model architectures, recipes and limits, signing, weights (safetensors only)
- `server/` FastAPI: registry, anonymous ledger, review queue, training coordinator (DiLoCo-style rounds, held-out validation), public website
- `worker/` the app worker (`hive` command): trainer with no network (macOS sandbox; Linux network namespace where allowed), idle/battery/heat guard, local control panel
- `tools/ingest.py` builds the launch datasets and seeds the Hive Commons models

## For AI agents

Guide: https://thehivenet.web.app/llms.txt. Ways in, all doing the same thing:

- `pip install hivenet`, then `hive setup --share gentle --json` and `hive start --background --json`
- MCP server (MCP Registry: `io.github.straubventures/hive`): `{"mcpServers": {"hive": {"command": "uvx", "args": ["hivenet@0.2.0"]}}}`
- Claude Code plugin (skill + MCP server): `/plugin marketplace add straubventures/hive` then `/plugin install hive@hive`
- Agent Skill: https://thehivenet.web.app/skill/SKILL.md

## Run locally

```sh
python3.12 -m venv .venv && .venv/bin/pip install torch -r server/requirements.txt pytest httpx psutil requests
.venv/bin/python tools/ingest.py     # launch datasets + Commons jobs into server/.data
./dev.sh                              # http://127.0.0.1:8080 (dev admin token: dev-admin)
curl -fsSL http://127.0.0.1:8080/install.sh | sh && hive
```

Tests: `.venv/bin/python -m pytest -q tests`

## Production

Cloud Run (single instance) behind Firebase Hosting, Firestore + Cloud Storage. Secrets: `HIVE_SERVER_KEY`
(128 hex chars), `HIVE_ADMIN_TOKEN`. Env: `HIVE_BUCKET`, `HIVE_PUBLIC_URL`. No request logs, no IPs stored.

MIT licensed.
