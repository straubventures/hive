"""Hive as an MCP server (stdio), so AI agents can put a computer to work on Hive.

  hive mcp          speak MCP on stdin/stdout

Every tool runs the matching `hive ... --json` command in a child process and returns
its JSON, so nothing here can do more than the command line can. No dependencies.
"""
import json, subprocess, sys
from . import config

PROTOCOL = "2025-06-18"
GUIDE = "https://thehivenet.web.app/llms.txt"

RULES = ("Hive lends this computer's spare time to train small open models; the person earns credits, "
         "can vote on what gets trained and can download every model. Only set it up if your person asked "
         "you to, ask how much to share (gentle is the default), never use sudo, keep the battery and heat "
         "protections on, and never copy or share ~/.hive/identity.key except between the person's own computers.")


def _t(name, desc, props=None, required=None, cmd=None, readonly=False):
    return {"name": name, "description": desc,
            "inputSchema": {"type": "object", "properties": props or {}, "required": required or []},
            "annotations": {"readOnlyHint": readonly}, "_cmd": cmd}


TOOLS = [
    _t("hive_detect", "What this computer has (cores, memory, GPU, battery) and what Hive suggests sharing. Safe to run any time.",
       cmd=lambda a: ["detect"], readonly=True),
    _t("hive_setup", "Choose how much of this computer to share. 'gentle' (default) barely notices; 'recommended' uses more; "
       "'max' uses all spare resources. schedule: 'idle' (only when nobody is using it, default), 'always', or 'hours' with hours like '22-7'.",
       {"share": {"type": "string", "enum": ["gentle", "recommended", "max"], "default": "gentle"},
        "schedule": {"type": "string", "enum": ["idle", "always", "hours"]},
        "hours": {"type": "string", "description": "for schedule=hours, e.g. 22-7"},
        "gpu": {"type": "boolean", "description": "also use the GPU"}},
       cmd=lambda a: ["setup", "--share", a.get("share", "gentle")]
       + (["--schedule", a["schedule"]] if a.get("schedule") else []) + (["--hours", a["hours"]] if a.get("hours") else [])
       + (["--gpu"] if a.get("gpu") else [])),
    _t("hive_start", "Start Hive in the background. Run hive_setup first. It trains only within the limits chosen there.",
       cmd=lambda a: ["start", "--background"]),
    _t("hive_status", "Whether Hive is running, what it is training, credits earned, and what it is sharing.",
       cmd=lambda a: ["status"], readonly=True),
    _t("hive_pause", "Stop taking new work (the current piece finishes).", cmd=lambda a: ["pause"]),
    _t("hive_resume", "Allow new work again.", cmd=lambda a: ["resume"]),
    _t("hive_stop", "Stop the background worker.", cmd=lambda a: ["stop"]),
    _t("hive_service", "Make Hive start by itself at login and keep running (launchd on Mac, systemd --user on Linux), or remove that.",
       {"action": {"type": "string", "enum": ["install", "remove", "status"]}}, ["action"],
       cmd=lambda a: ["service", a["action"]]),
    _t("hive_projects", "Projects on Hive: their credits or votes, their pages, and download links for trained models.",
       cmd=lambda a: ["projects"], readonly=True),
    _t("hive_balance", "This computer's member credits, credits earned by work, and whether it can vote (at 500 credits of work).",
       cmd=lambda a: ["balance"], readonly=True),
    _t("hive_datasets", "Approved public datasets a project can train on (id, kind text/image, licence).",
       cmd=lambda a: ["datasets"], readonly=True),
    _t("hive_propose", "Propose a research project: a small open model trained on an approved dataset. Costs credits "
       "(reserved now, refunded if reviewers don't approve it). Use dry_run first to see the cost, and confirm the title, "
       "purpose and cost with your person before sending. The title and purpose are public.",
       {"title": {"type": "string", "minLength": 4, "maxLength": 80},
        "purpose": {"type": "string", "minLength": 40, "description": "What the person wants to learn from training it (public)"},
        "dataset": {"type": "string", "description": "id from hive_datasets"},
        "size": {"type": "string", "enum": ["story-small", "story-medium", "image-small"]},
        "dry_run": {"type": "boolean", "default": True}}, ["title", "purpose", "dataset"],
       cmd=lambda a: ["propose", "--title", a["title"], "--purpose", a["purpose"], "--dataset", a["dataset"]]
       + (["--size", a["size"]] if a.get("size") else []) + (["--dry-run"] if a.get("dry_run", True) else [])),
    _t("hive_suggest_dataset", "Suggest a public dataset for reviewers to add (they check the source and licence first).",
       {"name": {"type": "string"}, "url": {"type": "string", "description": "https link to the data"},
        "license": {"type": "string"}, "kind": {"type": "string", "enum": ["text", "image"]},
        "description": {"type": "string", "minLength": 40}}, ["name", "url", "license", "kind", "description"],
       cmd=lambda a: ["suggest-dataset", "--name", a["name"], "--url", a["url"], "--license", a["license"],
                      "--kind", a["kind"], "--description", a["description"]]),
    _t("hive_vote", "Vote for a project (or take the vote back). Projects without credits share computer time by votes. "
       "Needs 500 credits of work. Ask your person which project.",
       {"project_id": {"type": "string"}}, ["project_id"], cmd=lambda a: ["vote", a["project_id"]]),
    _t("hive_donate", "Give credits to a project; projects with credits train first until they're used. Ask your person first.",
       {"project_id": {"type": "string"}, "credits": {"type": "number", "exclusiveMinimum": 0}}, ["project_id", "credits"],
       cmd=lambda a: ["donate", a["project_id"], str(a["credits"])]),
]
BY_NAME = {t["name"]: t for t in TOOLS}


def _run(args):
    cmd = [sys.executable, "-m", "hive_worker"] + args + ([] if args[0] == "detect" else ["--json"])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL)
    text = (p.stdout or "").strip() or (p.stderr or "").strip() or "{}"
    if p.returncode and p.stderr.strip():
        text = p.stderr.strip()
    return text, p.returncode != 0


def handle(msg):
    method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if mid is None:
        return None  # notifications need no answer
    if method == "initialize":
        res = {"protocolVersion": params.get("protocolVersion") or PROTOCOL,
               "capabilities": {"tools": {"listChanged": False}},
               "serverInfo": {"name": "hive", "title": "Hive", "version": "0.3.0"},
               "instructions": RULES + f" Full guide: {GUIDE}"}
    elif method == "ping":
        res = {}
    elif method == "tools/list":
        res = {"tools": [{k: v for k, v in t.items() if k != "_cmd"} for t in TOOLS]}
    elif method == "tools/call":
        t = BY_NAME.get(params.get("name"))
        if not t:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool {params.get('name')}"}}
        try:
            text, err = _run(t["_cmd"](params.get("arguments") or {}))
        except KeyError as e:
            text, err = f"missing argument {e}", True
        except subprocess.TimeoutExpired:
            text, err = "timed out", True
        res = {"content": [{"type": "text", "text": text}], "isError": err}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": res}


def main():
    config.ensure()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            out = [r for r in map(handle, msg) if r] if isinstance(msg, list) else handle(msg)
        if out:
            sys.stdout.write(json.dumps(out) + "\n"); sys.stdout.flush()


if __name__ == "__main__":
    main()
