"""hive — lend this computer's idle time to train open research models.

  hive            start the worker and open the control panel
  hive detect     print what this computer has and what Hive suggests
  hive --no-open  start without opening a browser
  hive --ref CODE you were invited by a friend (both of you get a bonus)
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
    config.ensure()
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
