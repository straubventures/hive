"""hive — lend this computer's idle time to train open research models.

  hive                         start the worker and open the control panel
  hive --no-open               start without opening a browser
  hive --ref CODE              you were invited by a friend (both of you get a bonus)

Without a browser (for scripts and AI agents; add --json to any of these):
  hive detect                  what this computer has and what Hive suggests
  hive setup --share gentle|recommended|max [--schedule always|idle|hours] [--hours 22-7] [--gpu]
  hive start --background      run in the background (log in ~/.hive/hive.log)
  hive service install|remove  start by itself at login and keep running (launchd / systemd)
  hive status                  what it's doing, credits, what it's sharing
  hive pause | hive resume     stop or allow new work
  hive stop                    stop the background worker
  hive projects                projects, their credits or votes, and download links
  hive balance                 your credits, and whether you can vote
  hive vote PROJECT_ID         vote (or take back a vote) once you have 500 credits of work
  hive donate PROJECT_ID N     give N credits to a project; it trains first until they're used
  hive datasets                approved datasets you can train on
  hive propose --title T --purpose P --dataset ID [--size story-small|story-medium|image-small] [--dry-run]
                               propose a research project (costs credits; refunded if not approved)
  hive suggest-dataset --name N --url URL --license L --kind text|image --description D
  hive mcp                     run as an MCP server on stdin/stdout (for AI agents)

Guide for agents: https://thehivenet.web.app/llms.txt
"""
import json, sys, time, threading, webbrowser
from . import config


def main():
    args = sys.argv[1:]
    if args and args[0] in ("-h", "--help", "help"):
        print(__doc__); return
    if args and args[0] == "detect":
        from .detect import detect
        print(json.dumps(detect(), indent=2)); return
    if args and args[0] == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main(); return
    config.ensure()
    from . import agent_cli
    if args and args[0] in agent_cli.COMMANDS:
        try:
            agent_cli.COMMANDS[args[0]](args[1:])
        except Exception as e:  # one clean line (or JSON), never a traceback
            msg = str(e).split(": ", 1)[-1] if str(e)[:3].isdigit() else str(e)
            print(json.dumps({"ok": False, "error": msg}) if "--json" in args else f"hive: {msg}", file=sys.stderr)
            sys.exit(1)
        return
    if args and args[0] == "start":
        if agent_cli.start(args[1:]):
            return
        args = args[1:] + ["--no-open"] if "--open" not in args else args[1:]
    if "--ref" in args and args.index("--ref") + 1 < len(args):
        st = config.settings(); st["ref"] = args[args.index("--ref") + 1].strip().lower()[:10]; config.save_settings(st)
    if "--setup-only" in args:
        return
    from .runner import Worker
    from .panel import serve
    url = f"http://127.0.0.1:{config.PANEL_PORT}/"
    w = Worker()
    try:
        serve(w)
    except OSError:  # most likely Hive is already running: just show its panel
        print(f"Hive is already running. Control panel: {url}")
        if "--no-open" not in args:
            webbrowser.open(url)
        return
    print(f"Hive worker {w.status['fp']} · server {config.SERVER}\nControl panel: {url}\nPress Ctrl+C to quit.")
    if "--no-open" not in args:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    t = threading.Thread(target=w.loop, daemon=True)
    t.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping…")
        w.stop_flag.set(); w.kill()


if __name__ == "__main__":
    main()
