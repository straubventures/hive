import json, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_mcp_lists_and_calls_tools():
    env = {**os.environ, "HIVE_HOME": tempfile.mkdtemp(), "HIVE_PANEL_PORT": "7798",
           "PYTHONPATH": f"{ROOT/'worker'}:{ROOT/'core'}"}
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "hive_status", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope"}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "hive_vote", "arguments": {}}}]
    p = subprocess.run([sys.executable, "-m", "hive_worker", "mcp"], input="\n".join(map(json.dumps, msgs)) + "\n",
                       capture_output=True, text=True, env=env, timeout=120)
    out = {m["id"]: m for m in map(json.loads, p.stdout.splitlines())}
    assert set(out) == {1, 2, 3, 4, 5}  # no reply to the notification
    assert out[1]["result"]["serverInfo"]["name"] == "hive" and "sudo" in out[1]["result"]["instructions"]
    names = {t["name"] for t in out[2]["result"]["tools"]}
    assert {"hive_setup", "hive_start", "hive_status", "hive_vote", "hive_donate", "hive_propose", "hive_datasets", "hive_suggest_dataset"} <= names
    st = json.loads(out[3]["result"]["content"][0]["text"])
    assert st["running"] is False and out[3]["result"]["isError"] is False
    assert out[4]["error"]["code"] == -32602
    assert out[5]["result"]["isError"] is True
