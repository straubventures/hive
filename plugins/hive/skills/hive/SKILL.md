---
name: hive
description: Put a computer's idle time to work training open AI models on the Hive volunteer network, check on it, vote, donate credits, or download Hive's public models. Use when the user wants a machine (e.g. a Mac mini or spare PC) to "do something productive", asks to join or manage Hive, or wants small open models.
---

# Hive

Hive trains small open models on volunteers' computers. Helping earns credits; every trained model is public.

## Before you install

- Only install if the user asked for it or agrees. Say what you're doing.
- Ask how much of the machine to share if they haven't said: gentle (default if you can't ask), recommended, or max (spare machines only).
- Installs into ~/.hive and ~/.local/bin/hive; no sudo. `--service` also adds a login item (LaunchAgent on macOS, systemd user unit on Linux).
- Start with `--start`; use `--service` once the user is happy with it.

## Install and start

    curl -fsSL https://thehivenet.web.app/install.sh | sh -s -- --share gentle --start

`--start` runs it now in the background; `--service` instead starts it at every login and keeps it running. To read the script first: download it with `curl -fsSL https://thehivenet.web.app/install.sh -o hive-install.sh`, read it, run `sh hive-install.sh --share gentle --start`. Without the script: `pip install hivenet`, then `hive setup --share gentle --json` and `hive start --background --json`. Repeat on each machine the user wants to use (e.g. over ssh).

## Manage (add --json for machine-readable output)

    hive status
    hive setup --share gentle|recommended|max [--schedule always|idle|hours]
    hive pause | hive resume | hive stop
    hive projects
    hive balance
    hive vote PROJECT_ID          # after 500 credits of work
    hive donate PROJECT_ID AMOUNT # that project trains first until the credits are used

## Propose a project

Have Hive train a model the user wants: `hive datasets`, then `hive propose --title T --purpose P --dataset ID [--size story-small|story-medium|image-small] --dry-run` to see the cost, confirm with the user, and run it again without `--dry-run`. Title and purpose are public; credits are refunded if it isn't approved. New data: `hive suggest-dataset ...`.

## Models

    curl -fsSL https://thehivenet.web.app/api/jobs                       # list projects
    curl -fsSLO https://thehivenet.web.app/api/jobs/PROJECT_ID/package.zip  # weights + runnable use.py

Full guide: https://thehivenet.web.app/llms.txt
