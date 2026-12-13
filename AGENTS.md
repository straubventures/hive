# AGENTS.md

Notes for coding agents working on this repository. (If you're an AI agent that wants to *use* Hive, to put a computer to work or download models, read https://thehivenet.web.app/llms.txt instead.)

## What's here

- `core/hive_core/`: shared, audited code used by the server and the worker. The only two model architectures (byte-level GPT, small CNN), recipes and limits (`recipes.py`), signing (ML-DSA-65 + Ed25519, `signing.py`), weights (safetensors only), data.
- `server/app/`: FastAPI server. `main.py` (API, admin, downloads, discovery routes), `coordinator.py` (training rounds, held-out validation), `store.py` (Firestore/GCS in production, files in dev), `screen.py` + `safety.py` (dataset and proposal screening), `events.py`, installer templates (`install.sh`, `install.ps1`), `agents/` (llms.txt and SKILL.md, served with `__SERVER__` replaced), `static/` (the website, plain HTML + JS, no build step).
- `worker/hive_worker/`: the app (`hive` command): runner, sandboxed trainer (`train_job.py`), idle/battery/heat guard, local control panel (`panel.py` + `panel.html` on 127.0.0.1:7777), signed self-update, MCP server (`mcp_server.py`).
- `tools/`: `ingest.py` (launch datasets and seed models), `build_pypi.sh` (the `hivenet` package).
- `packaging/pypi`, `server.json` (MCP Registry), `.claude-plugin/` + `plugins/hive` (Claude Code plugin).
- `tests/`: pytest, no network needed.

## Set up and test

```sh
python3.12 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r server/requirements.txt pytest httpx psutil requests
HIVE_DATA=$(mktemp -d) .venv/bin/python -m pytest -q tests
```

Always point `HIVE_DATA` at a fresh temporary folder for tests so they never touch `server/.data`. CI (`.github/workflows/ci.yml`) runs the same suite on Python 3.12 and checks the worker imports:

```sh
PYTHONPATH=core:worker .venv/bin/python -c "import hive_worker.runner, hive_worker.panel, hive_worker.train_job"
```

## Run locally

```sh
.venv/bin/python tools/ingest.py                    # launch datasets + seed models into server/.data
OTEL_SDK_DISABLED=true HIVE_KAFKA_MOCK=1 ./dev.sh   # http://127.0.0.1:8080, dev admin token: dev-admin
curl -fsSL http://127.0.0.1:8080/install.sh | sh && hive
```

## Rules of the road

- Keep things in sync: `server/app/agents/SKILL.md` and `plugins/hive/skills/hive/SKILL.md` (a test checks this); `recipes.PRESETS` and the `PRESETS` in `static/js/contribute.js`; the version in `packaging/pypi`, `server.json`, the plugin files and the `hivenet@X` pins.
- Tasks sent to workers are data, never code. Don't add anything that lets a recipe, dataset or model file run code on a member's computer (no pickle, no plugins, no shell).
- Privacy: the server never reads or stores IP addresses, and request logging stays off (`--no-access-log`). Members are anonymous keys; don't add accounts, cookies, analytics or trackers.
- Copy on the site and in the app is calm and plain, never scary. Say "admins", not "operator". Explain held-out loss as "test data it never trained on".
- New public site pages need a unique `<title>` and description, a canonical link to `https://thehivenet.web.app/...`, Open Graph and Twitter tags, and an entry in `SITE_PAGES` (the sitemap) in `server/app/main.py`. `tests/test_discovery.py` checks this.
- Production data changes must be additive. Never commit secrets (`HIVE_SERVER_KEY`, `HIVE_ADMIN_TOKEN`).
- Every user-facing change should come with a test in `tests/`.
