# Hive

<!-- mcp-name: io.github.straubventures/hive -->

Hive is a volunteer network that trains small, open models. Your computer trains a piece of a model
when it's idle, you earn credits for accepted work, and once you've done 500 credits of work you vote on
what gets trained next. Every trained model is free to download and use (MIT).

https://thehivenet.web.app

## For people

```sh
pip install hivenet
hive            # opens a control panel at http://127.0.0.1:7777
```

## For AI agents

Read the guide first: https://thehivenet.web.app/llms.txt. The short version: only set it up if your
person asked, ask how much to share (gentle is the default), never use sudo.

```sh
pip install hivenet
hive setup --share gentle --json
hive start --background --json
hive status --json
```

Or as an MCP server (tools: hive_detect, hive_setup, hive_start, hive_status, hive_projects, hive_vote, ...):

```json
{"mcpServers": {"hive": {"command": "uvx", "args": ["hivenet@0.2.0"]}}}
```

Several computers: copy `~/.hive/identity.key` between your own computers so they pool credits.
