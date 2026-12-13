"""Decides, every few seconds, whether training is allowed right now. Training
pauses the moment you use the computer (in idle mode), unplug it, or it runs hot."""
import ctypes, os, platform, re, subprocess, time
import psutil

SYS = platform.system()


def idle_seconds() -> float | None:
    try:
        if SYS == "Darwin":
            out = subprocess.run(["ioreg", "-c", "IOHIDSystem", "-d", "4"], capture_output=True, text=True, timeout=3).stdout
            m = re.search(r'"HIDIdleTime" = (\d+)', out)
            return int(m.group(1)) / 1e9 if m else None
        if SYS == "Windows":
            class LII(ctypes.Structure):
                _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]
            lii = LII(); lii.cbSize = ctypes.sizeof(LII)
            ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii))
            return (ctypes.windll.kernel32.GetTickCount() - lii.dwTime) / 1000
        out = subprocess.run(["xprintidle"], capture_output=True, text=True, timeout=3).stdout
        return int(out.strip()) / 1000
    except Exception:
        return None


def on_battery() -> bool:
    b = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return bool(b and not b.power_plugged)


_objc = None


def mac_thermal_state() -> int | None:
    """macOS's own heat reading (NSProcessInfo.thermalState): 0 nominal, 1 fair, 2 serious, 3 critical.
    Works on Apple Silicon and Intel, no extra packages."""
    global _objc
    try:
        if _objc is None:
            ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
            _objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.dylib")
            _objc.objc_getClass.restype = _objc.sel_registerName.restype = ctypes.c_void_p
            _objc.objc_getClass.argtypes = _objc.sel_registerName.argtypes = [ctypes.c_char_p]
        send = ctypes.cast(_objc.objc_msgSend, ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p))
        info = send(_objc.objc_getClass(b"NSProcessInfo"), _objc.sel_registerName(b"processInfo"))
        state = ctypes.cast(_objc.objc_msgSend, ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p))
        return int(state(info, _objc.sel_registerName(b"thermalState")))
    except Exception:
        return None


def too_hot() -> bool:
    try:
        if SYS == "Darwin":
            st = mac_thermal_state()
            if st is not None:
                return st >= 2  # "serious": macOS is already slowing things down to cool off
            out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=3).stdout
            m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
            return bool(m and int(m.group(1)) < 90)
        temps = psutil.sensors_temperatures() if hasattr(psutil, "sensors_temperatures") else {}
        return any(t.current and t.current > 85 for ts in temps.values() for t in ts)
    except Exception:
        return False


def in_hours(start, end, hour=None):
    h = time.localtime().tm_hour if hour is None else hour
    return start <= h < end if start <= end else h >= start or h < end


def blocked(s) -> str | None:
    """Return why training must pause right now, or None if it may run."""
    if not s.get("enabled"):
        return "stopped"
    if s.get("pause_on_battery") and on_battery():
        return "on battery"
    if s.get("pause_when_hot") and too_hot():
        return "computer is warm"
    if s["schedule"] == "hours" and not in_hours(*s["hours"]):
        return f"outside your hours ({s['hours'][0]}:00–{s['hours'][1]}:00)"
    if s["schedule"] == "idle":
        idle = idle_seconds()
        if idle is None and SYS == "Linux" and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return "can't tell when you're using this computer (install xprintidle, or pick set hours)"
        if idle is not None and idle < s.get("idle_minutes", 2) * 60:
            return "you're using the computer"
    return None
