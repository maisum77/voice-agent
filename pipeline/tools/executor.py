"""The executor: the runtime side of every function in ``schema.py``.

The schema declares the function surface; the policy authorizes it; this
module performs it. The three are separate on purpose: a handler can be
simple and honest about the platform it runs on, because everything upstream
of it has already been validated.

Design rules
------------
* A handler never trusts its arguments beyond the schema: paths are
  expanded, shell timeouts are capped, package/service/power vocabulary is
  whitelist-matched before it reaches a subprocess command line.
* A missing backend raises :class:`ToolError` with the fix in its message.
  The agent never fakes success — the persona prompt promises "do not claim
  to have executed an action unless the OS runtime confirms it", so the
  runtime has to mean "executed" when it says so.
* Everything the executor does lands in the audit log (``audit.py``),
  executed or refused, including the reason.

The executor is deliberately process-local and boring. Privileged plumbing
(polkit rules for services and power, an apt wrapper that remembers the
confirmation) is the deploy layer's job; until that exists, privileged
actions fail exactly like a user's own unprivileged shell would, with the
real error in the message.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import itertools
from dataclasses import dataclass
from pathlib import Path

from . import policy
from .audit import AuditLogger
from .schema import FUNCTIONS_BY_NAME

# --------------------------------------------------------------------------
# Result and errors
# --------------------------------------------------------------------------


@dataclass
class ToolError(Exception):
    """A handler could not do the thing. The message is user-facing."""

    message: str

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.message


@dataclass
class Result:
    """What one tool call came to."""

    name: str
    ok: bool = False
    output: str = ""
    error: str | None = None
    needs_confirmation: bool = False
    confirm_reason: str | None = None
    risk: str = ""
    decision_reason: str = ""
    duration_s: float | None = None
    executed: bool = False
    tainted: bool = False
    """True when the result came from a network/browser/vision source. A
    voice session that consumed tainted output may only write external facts
    to memory (plan F4); the daemon carries this flag on every tool.result
    event."""

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "ok": self.ok,
            "executed": self.executed,
            "output": self.output,
            "error": self.error,
            "needs_confirmation": self.needs_confirmation,
            "confirm_reason": self.confirm_reason,
            "risk": self.risk,
            "tainted": self.tainted,
        }


MAX_OUTPUT = 4000
MAX_TIMEOUT = 120
DEFAULT_SHELL_TIMEOUT = 20
MAX_READ = 256 * 1024
MAX_LIST = 500
PROC_ROWS = 40


def _platform() -> str:
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform == "darwin":
        return "darwin"
    raise ToolError(f"unsupported platform: {sys.platform!r} (targets are Linux and macOS)")


def _run(cmd: list[str], *, cwd: str | None = None, timeout: float | None = None,
         check: bool = False) -> tuple[int, str]:
    """Run a command without a shell. Raise ToolError when the binary is missing."""
    exe = shutil.which(cmd[0])
    if exe is None:
        raise ToolError(f"backend not installed: {cmd[0]!r}")
    try:
        proc = subprocess.run(
            [exe, *cmd[1:]], cwd=cwd, timeout=timeout,
            capture_output=True, text=True, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"command timed out after {timeout:.0f}s: {cmd[0]!r}") from exc
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ToolError(detail or f"{cmd[0]} failed with exit code {proc.returncode}")
    out = (proc.stdout or "").strip()
    return proc.returncode, out


def _as_applescript(value: str) -> str:
    """Quote a string for embedding in an ``osascript -e`` one-liner."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _expand(path: str) -> Path:
    return Path(os.path.expanduser(str(path or "")))


def _slug(key: str) -> str:
    """A fact key becomes a single-level filename."""
    text = re.sub(r"[^a-z0-9]+", "-", str(key).strip().lower()).strip("-")
    return text[:60] or uuid.uuid5(uuid.NAMESPACE_URL, str(key)).hex[:12]


# --------------------------------------------------------------------------
# Handlers. Each takes the call's arguments and returns JSON-able output.
# --------------------------------------------------------------------------


def _h_shell_run(a: dict) -> dict:
    command = str(a.get("command", "")).strip()
    timeout = float(a.get("timeout") or DEFAULT_SHELL_TIMEOUT)
    timeout = min(max(timeout, 1.0), MAX_TIMEOUT)
    cwd = a.get("cwd")
    cwd = str(_expand(cwd)) if cwd else None
    if cwd and not Path(cwd).is_dir():
        raise ToolError(f"cwd does not exist: {cwd}")
    try:
        proc = subprocess.run(
            command, shell=True, cwd=cwd, timeout=timeout,
            capture_output=True, text=True, check=False,
            env={k: v for k, v in os.environ.items()
                 if k in ("PATH", "HOME", "USER", "SHELL", "LANG", "LC_ALL",
                          "TMPDIR", "DISPLAY", "WAYLAND_DISPLAY",
                          "XDG_RUNTIME_DIR", "XDG_CURRENT_DESKTOP", "TERM")},
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"command timed out after {timeout:.0f}s: {command[:80]!r}") from exc
    output = (proc.stdout or "") + ((("\n[stderr] " + proc.stderr) if proc.stderr else ""))
    if len(output) > MAX_OUTPUT:
        output = output[:MAX_OUTPUT] + f"...[{len(output)} chars total]"
    body = {"returncode": proc.returncode, "output": output.strip()}
    if proc.returncode != 0:
        body["note"] = "non-zero exit; the command ran, it did not succeed"
    return body


def _h_fs_read(a: dict) -> dict:
    path = _expand(a.get("path", ""))
    if not path.is_file():
        raise ToolError(f"not a file: {path}")
    size = path.stat().st_size
    if size > MAX_READ:
        raise ToolError(
            f"file is {size / 1e6:.1f} MB; the read cap is {MAX_READ // 1024} KB. "
            "Use shell.run (head/tail/grep) for big files.")
    blob = path.read_bytes()
    if b"\x00" in blob[:1024]:
        raise ToolError("binary file; read it with shell.run (file, strings, xxd) instead")
    return {"path": str(path), "bytes": size, "content": blob.decode("utf-8", "replace")}


def _h_fs_write(a: dict) -> dict:
    path = _expand(a.get("path", ""))
    if path.suffix in (".sqlite", ".sqlite3", ".db"):
        raise ToolError("refuses to write database files from the text handler")
    content = str(a.get("content", ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.is_dir():
        raise ToolError(f"path is a directory: {path}")
    existed = path.exists()
    path.write_text(content, encoding="utf-8")
    return {"path": str(path), "bytes": len(content.encode("utf-8")),
            "created": not existed}


def _h_fs_list(a: dict) -> dict:
    path = _expand(a.get("path", ""))
    if not path.is_dir():
        raise ToolError(f"not a directory: {path}")
    rows = []
    for entry in itertools.islice(path.iterdir(), MAX_LIST):
        try:
            stat = entry.stat(follow_symlinks=False)
            is_link = entry.is_symlink()
            is_dir = entry.is_dir() and not is_link
            rows.append({
                "name": entry.name,
                "type": "dir" if is_dir else ("link" if is_link else "file"),
                "bytes": stat.st_size if not is_dir else None,
            })
        except OSError:
            continue
    rows.sort(key=lambda r: r["name"])
    return {"path": str(path), "count": len(rows), "truncated": len(rows) == MAX_LIST,
            "entries": rows}


def _two_paths(a: dict) -> tuple[Path, Path]:
    src, dst = _expand(a.get("src", "")), _expand(a.get("dst", ""))
    if not src.exists():
        raise ToolError(f"src does not exist: {src}")
    if dst.exists():
        raise ToolError(f"dst already exists; remove it first: {dst}")
    return src, dst


def _h_fs_move(a: dict) -> dict:
    src, dst = _two_paths(a)
    shutil.move(str(src), str(dst))
    return {"src": str(src), "dst": str(dst), "moved": True}


def _h_fs_copy(a: dict) -> dict:
    src, dst = _two_paths(a)
    if src.is_dir():
        shutil.copytree(str(src), str(dst))
    else:
        shutil.copy2(str(src), str(dst))
    return {"src": str(src), "dst": str(dst), "copied": True}


def _h_fs_delete(a: dict) -> dict:
    path = _expand(a.get("path", ""))
    if not path.exists():
        raise ToolError(f"already gone: {path}")
    if path.is_dir():
        if not a.get("recursive"):
            if any(path.iterdir()):
                raise ToolError(
                    f"directory {path} is not empty; pass recursive=true to delete it")
            path.rmdir()
        else:
            n = sum(1 for _ in path.rglob("*"))
            shutil.rmtree(path)
            return {"path": str(path), "deleted": True, "entries_removed": n}
    else:
        path.unlink()
    return {"path": str(path), "deleted": True}


def _h_proc_list(a: dict) -> dict:
    import psutil  # after: the daemon imports the module lazily too
    sort_by = str(a.get("sort_by") or "memory").lower()
    if sort_by not in ("cpu", "memory", "pid"):
        raise ToolError("sort_by must be cpu, memory or pid")
    rows = []
    for proc in psutil.process_iter():
        try:
            with proc.oneshot():
                info = proc.as_dict(attrs=("pid", "name", "username", "memory_info"))
                rss = (info.get("memory_info").rss if info.get("memory_info") else 0) or 0
                rows.append({"pid": info["pid"], "name": info["name"] or "?",
                             "user": info.get("username") or "?", "rss_mb": round(rss / 2**20, 1),
                             "cpu_percent": proc.cpu_percent(interval=None) or 0.0})
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    key = {"cpu": lambda r: (-r["cpu_percent"], -r["rss_mb"]),
           "memory": lambda r: -r["rss_mb"],
           "pid": lambda r: r["pid"]}[sort_by]
    rows.sort(key=key)
    return {"total": len(rows), "sort_by": sort_by,
            "note": "cpu_percent is 0.0 on the first sample after startup",
            "top": rows[:PROC_ROWS]}


def _h_proc_kill(a: dict) -> dict:
    import psutil
    try:
        pid = int(a["pid"])
    except (KeyError, TypeError, ValueError):
        raise ToolError("pid must be an integer")
    if pid <= 1:
        raise ToolError("refuses to signal pid <= 1")
    if pid == os.getpid():
        raise ToolError("refuses to signal own process")
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        raise ToolError(f"no process with pid {pid}")
    signal_name = str(a.get("signal") or "TERM").upper()
    sig = signal_map(signal_name)
    try:
        proc.send_signal(sig)
    except psutil.AccessDenied:
        raise ToolError(f"access denied killing pid {pid}; it is owned by another user")
    return {"pid": pid, "name": proc.name(), "signal": signal_name, "sent": True}


def signal_map(name: str) -> int:
    import signal
    if name.isdigit():
        return int(name)
    sig = getattr(signal, f"SIG{name}", None)
    if sig is None:
        raise ToolError(f"unknown signal {name!r} (SIGTERM, SIGINT, SIGKILL ...)")
    return sig


def _h_app_launch(a: dict) -> dict:
    name = str(a.get("name", "")).strip()
    if not name:
        raise ToolError("app name is empty")
    if _platform() == "darwin":
        rc, _ = _run(["open", "-a", name])
        if rc != 0:
            raise ToolError(f"macOS could not launch app {name!r}")
        return {"app": name, "launched": True, "how": "open -a"}
    # Linux target: desktop entries are the honest unit of an "app".
    desktop = name.lower().replace(" ", "-")
    if not desktop.endswith(".desktop"):
        desktop += ".desktop"
    known = _linux_desktop_files()
    match = next((d for d in known if d.lower() == desktop),
                 next((d for d in known if d.startswith(desktop[:-9])), None))
    if match is None:
        raise ToolError(
            f"no desktop entry matches {name!r}; install/ship one for the app "
            f"(looked for {desktop} among {len(known)} entries)")
    rc, out = _run(["gtk-launch", match[:-9]], timeout=10)
    if rc != 0:
        raise ToolError(f"gtk-launch {match} failed: {out or 'no output'}")
    return {"app": name, "desktop": match, "launched": True}


def _linux_desktop_files() -> list[str]:
    dirs = [Path("/usr/share/applications"), Path.home() / ".local/share/applications",
            Path("/var/lib/flatpak/exports/share/applications")]
    found: set[str] = set()
    for d in dirs:
        if d.is_dir():
            found.update(p.name for p in d.glob("*.desktop"))
    return sorted(found)


def _h_app_focus(a: dict) -> dict:
    name = str(a.get("name", "")).strip()
    if _platform() == "darwin":
        script = f'tell application {_as_applescript(name)} to activate'
        rc, out = _run(["osascript", "-e", script])
        if rc != 0:
            raise ToolError(out or f"could not focus {name!r}")
        return {"app": name, "focused": True}
    rc, out = _run(["wmctrl", "-a", name], timeout=5)
    if rc != 0:
        raise ToolError(out or f"wmctrl could not focus {name!r} (X11 only; "
                               "on Wayland use the app's own API)")
    return {"app": name, "focused": True}


def _h_app_close(a: dict) -> dict:
    name = str(a.get("name", "")).strip()
    if _platform() == "darwin":
        script = f'tell application {_as_applescript(name)} to quit'
        rc, out = _run(["osascript", "-e", script])
        if rc != 0:
            raise ToolError(out or f"could not close {name!r}")
        return {"app": name, "closed": True, "graceful": True}
    rc, out = _run(["wmctrl", "-ic", name], timeout=5)
    if rc != 0:
        raise ToolError(out or f"wmctrl could not close a window matching {name!r}")
    return {"app": name, "closed": True, "graceful": True}


def _h_sys_info(a: dict) -> dict:
    import psutil
    what = str(a.get("what") or "all").lower()
    allowed = {"cpu", "memory", "disk", "battery", "all"}
    if what not in allowed:
        raise ToolError(f"what must be one of {sorted(allowed)}")
    out: dict = {}
    if what in ("cpu", "all"):
        out["cpu"] = {"percent": psutil.cpu_percent(interval=0.2), "cores": psutil.cpu_count()}
    if what in ("memory", "all"):
        vm = psutil.virtual_memory()
        out["memory"] = {"total_gb": round(vm.total / 2**30, 1),
                         "used_gb": round(vm.used / 2**30, 1),
                         "free_gb": round(vm.available / 2**30, 1),
                         "percent": vm.percent}
    if what in ("disk", "all"):
        for label, path in (("root", "/"), ("home", str(Path.home()))):
            try:
                du = psutil.disk_usage(path)
                out[f"disk_{label}"] = {"total_gb": round(du.total / 2**30, 1),
                                        "free_gb": round(du.free / 2**30, 1),
                                        "percent": du.percent}
            except OSError:
                pass
    if what in ("battery", "all"):
        try:
            bat = psutil.sensors_battery()
        except (psutil.NotImplementedError, AttributeError):
            bat = None
        out["battery"] = ({"percent": round(bat.percent, 0), "plugged_in": bool(bat.power_plugged)}
                          if bat else None)
    return out


def _h_sys_service(a: dict) -> dict:
    action = str(a.get("action", "")).lower()
    name = str(a.get("name", "")).strip()
    if action not in ("status", "start", "stop", "restart", "disable"):
        raise ToolError(f"action must be one of status/start/stop/restart/disable, got {action!r}")
    if not re.fullmatch(r"[A-Za-z0-9_.@-]+", name) or ".." in name:
        raise ToolError(f"invalid service name: {name!r}")
    if _platform() == "darwin":
        raise ToolError("sys.service is systemd-only; the macOS dev box has launchctl "
                        "(not mapped yet by design)")
    unit = name if name.endswith((".service", ".socket", ".timer")) else name + ".service"
    if action == "status":
        rc, out = _run(["systemctl", "status", unit], timeout=10)
        return {"unit": unit, "status_exit": rc, "output": out[:MAX_OUTPUT]}
    rc, out = _run(["systemctl", action, unit], timeout=15)
    if rc != 0:
        raise ToolError(out or f"systemctl {action} {unit} failed; needs polkit authorization "
                               "on the target")
    return {"unit": unit, action: True, "output": out[:200]}


def _h_sys_power(a: dict) -> dict:
    action = str(a.get("action", "")).lower()
    plat = _platform()
    cmds = {
        "linux": {"lock": ["loginctl", "lock-session"],
                  "suspend": ["systemctl", "suspend"],
                  "reboot": ["systemctl", "reboot"],
                  "shutdown": ["systemctl", "poweroff"]},
        "darwin": {"lock": ["pmset", "displaysleepnow"],
                   "suspend": ["pmset", "sleepnow"],
                   "reboot": ["osascript", "-e", 'tell application "System Events" to restart'],
                   "shutdown": ["osascript", "-e", 'tell application "System Events" to shut down']},
    }
    if action not in cmds[plat]:
        raise ToolError(f"action must be one of lock/suspend/reboot/shutdown, got {action!r}")
    rc, out = _run(cmds[plat][action], timeout=12)
    if rc != 0:
        raise ToolError(out or f"{action} rejected by the OS (check polkit/authorization)")
    return {"action": action, "requested": True,
            "note": "the OS accepted the request; shutdown/reboot are asynchronous"}


def _h_sys_pkg(a: dict) -> dict:
    action = str(a.get("action", "")).lower()
    name = str(a.get("name", "")).strip()
    if action not in ("install", "remove", "update"):
        raise ToolError(f"action must be one of install/remove/update, got {action!r}")
    if not re.fullmatch(r"[A-Za-z0-9]+([.+-][A-Za-z0-9]+)*", name):
        raise ToolError(f"invalid package name: {name!r}")
    plat = _platform()
    if plat == "darwin":
        manager, cmd = "brew", {"install": ["brew", "install", name],
                                "remove": ["brew", "uninstall", name],
                                "update": ["brew", "upgrade", name]}[action]
    else:
        if shutil.which("apt-get") is None:
            raise ToolError("only apt is mapped on Linux so far (dnf/pacman: add a backend)")
        cmd = {"install": ["apt-get", "install", "-y", name],
               "remove": ["apt-get", "remove", "-y", name],
               "update": ["apt-get", "install", "-y", "--only-upgrade", name]}[action]
        manager = "apt"
    try:
        rc, out = _run(cmd, timeout=300)
    except ToolError:
        raise
    if rc != 0:
        hint = "needs root or polkit; wire the confirmation dialog's privileged runner here"
        raise ToolError((out or f"{manager} {action} {name} failed") + f"\n[{hint}]")
    return {"action": action, "package": name, "manager": manager, "output": out[:MAX_OUTPUT]}


def _h_ui_notify(a: dict) -> dict:
    title, body = str(a.get("title", "")).strip(), str(a.get("body", "")).strip()
    if _platform() == "darwin":
        script = f'display notification {_as_applescript(body)} with title {_as_applescript(title)}'
        rc, out = _run(["osascript", "-e", script])
        if rc != 0:
            raise ToolError(out or "notification failed")
        return {"notified": True}
    rc, out = _run(["notify-send", "-a", "voice-agent", title, body])
    if rc != 0:
        raise ToolError(out or "notification failed")
    return {"notified": True}


def _h_ui_clipboard(a: dict) -> dict:
    action = str(a.get("action", "")).lower()
    if action not in ("get", "set"):
        raise ToolError("action must be get or set")
    plat = _platform()
    if plat == "darwin":
        if action == "get":
            _rc, text = _run(["pbpaste"])
            return {"clipboard": text}
        proc = subprocess.run(["pbcopy"], input=str(a.get("text", "")),
                              text=True, capture_output=True, check=False)
        if proc.returncode != 0:
            raise ToolError((proc.stderr or "").strip() or "pbcopy failed")
        return {"clipboard": "set"}
    if action == "get":
        for paste in (["wl-paste"], ["xclip", "-selection", "clipboard", "-o"]):
            if shutil.which(paste[0]):
                return {"clipboard": _run(paste)[1]}
        raise ToolError("no clipboard getter found (wl-paste / xclip)")
    for copy, args in (("wl-copy", None), ("xclip", ["-selection", "clipboard"])):
        if shutil.which(copy):
            argv = [copy] + (args or [])
            proc = subprocess.run(argv, input=str(a.get("text", "")),
                                  text=True, capture_output=True, check=False)
            if proc.returncode == 0:
                return {"clipboard": "set"}
    raise ToolError("no clipboard setter found (wl-copy / xclip)")


def _h_ui_volume(a: dict) -> dict:
    action = str(a.get("action", "")).lower()
    if action not in ("get", "set", "mute", "unmute"):
        raise ToolError(f"action must be get/set/mute/unmute, got {action!r}")
    if _platform() == "darwin":
        if action == "get":
            _, out = _run(["osascript", "-e", "output volume of (get volume settings)"])
            return {"level": int(out or 0)}
        if action == "set":
            raw = a.get("level")
            if raw is None:
                raise ToolError("set needs an integer level 0-100")
            level = int(raw)
            if level and not 0 <= level <= 100:
                raise ToolError("level must be 0-100")
            rc, out = _run(["osascript", "-e", f"set volume output volume {level}"])
            if rc != 0:
                raise ToolError(out or "volume set failed")
            return {"level": level, "set": True}
        muted = "true" if action == "mute" else "false"
        rc, out = _run(["osascript", "-e", "set volume output muted " + muted])
        if rc != 0:
            raise ToolError(out or f"volume {action} failed")
        return {action: True}
    if shutil.which("pamixer"):
        if action == "get":
            return {"level": int(_run(["pamixer", "--get-volume"])[1] or 0)}
        if action == "set":
            level = int(a.get("level") or 0)
            if not 0 <= level <= 100:
                raise ToolError("level must be 0-100")
            _run(["pamixer", "--set-volume", str(level)], check=True)
            return {"level": level, "set": True}
        _run(["pamixer", "-m" if action == "mute" else "-u"], check=True)
        return {action: True}
    if shutil.which("pactl"):
        if action == "get":
            _, out = _run(["pactl", "get-sink-volume", "@DEFAULT_SINK@"])
            pct = re.search(r"(\d+)%", out or "")
            return {"level": int(pct.group(1)) if pct else 0}
        if action == "set":
            level = int(a.get("level") or 0)
            if not 0 <= level <= 100:
                raise ToolError("level must be 0-100")
            _run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{level}%"], check=True)
            return {"level": level, "set": True}
        state = "1" if action == "mute" else "0"
        _run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", state], check=True)
        return {action: True}
    raise ToolError("no volume backend found (pamixer / pactl)")


def _h_mem_read(a: dict) -> dict:
    from ..memory.store import MemoryStore  # late import: memory is optional
    store = MemoryStore()
    key = a.get("key")
    if key:
        value = store.get(str(key))
        if value is None:
            return {"key": key, "found": False,
                    "hint": "nothing remembered under that key (mem.write stores facts)"}
        return {"key": key, "found": True, "value": value}
    return {"profile": store.profile_summary(), "keys": store.keys()}


def _h_mem_write(a: dict) -> dict:
    from ..memory.store import MemoryStore
    store = MemoryStore()
    key = str(a.get("key", "")).strip()
    value = str(a.get("value", "")).strip()
    if not key or not value:
        raise ToolError("mem.write needs a key and a value")
    path = store.upsert_fact(key, value, source="voice")
    return {"key": key, "saved": str(path),
            "note": "memory is stored as a Markdown fact and indexed for recall"}


HANDLERS: dict[str, object] = {
    "shell.run": _h_shell_run,
    "fs.read": _h_fs_read,
    "fs.write": _h_fs_write,
    "fs.list": _h_fs_list,
    "fs.move": _h_fs_move,
    "fs.copy": _h_fs_copy,
    "fs.delete": _h_fs_delete,
    "proc.list": _h_proc_list,
    "proc.kill": _h_proc_kill,
    "app.launch": _h_app_launch,
    "app.focus": _h_app_focus,
    "app.close": _h_app_close,
    "sys.info": _h_sys_info,
    "sys.power": _h_sys_power,
    "sys.service": _h_sys_service,
    "sys.pkg": _h_sys_pkg,
    "ui.notify": _h_ui_notify,
    "ui.clipboard": _h_ui_clipboard,
    "ui.volume": _h_ui_volume,
    "mem.read": _h_mem_read,
    "mem.write": _h_mem_write,
}


# --------------------------------------------------------------------------
# The executor: policy gate -> handler -> audit
# --------------------------------------------------------------------------


class Executor:
    """Runs policy-checked tool calls and logs everything."""

    def __init__(self, audit: AuditLogger | None = None):
        self.audit = audit or AuditLogger()
        self.unsupported = sorted(
            n for n in FUNCTIONS_BY_NAME if n not in HANDLERS
        )
        if self.unsupported:
            raise RuntimeError(f"schema functions without a handler: {self.unsupported}")

    @property
    def capabilities(self) -> list[dict]:
        out = []
        for name, fn in FUNCTIONS_BY_NAME.items():
            out.append({"name": name, "description": fn.description,
                        "signature": fn.signature(), "risk": fn.risk, "confirm": fn.confirm,
                        "parameters": [p.name for p in fn.params]})
        return out

    def execute(self, call: dict, user_text: str = "", confirmed: bool = False) -> Result:
        name = call.get("name") if isinstance(call, dict) else ""
        args = call.get("arguments") if isinstance(call, dict) else None
        if not isinstance(args, dict):
            args = {}
        fn = FUNCTIONS_BY_NAME.get(name or "")
        decision = policy.check({"name": name, "arguments": args}, user_text)
        started = time.perf_counter()

        if not decision.allowed:
            return self._finish(name, args, user_text, decision, started,
                                Result(name=name, ok=False, error=decision.reason,
                                       risk=decision.risk, decision_reason=decision.reason))
        if decision.needs_confirmation and not confirmed:
            return self._finish(name, args, user_text, decision, started,
                                Result(name=name, needs_confirmation=True, ok=False,
                                       confirm_reason=decision.reason,
                                       risk=decision.risk, decision_reason=decision.reason))
        if fn is None:  # unreachable: policy refuses unknown functions first
            raise ToolError(f"no handler for {name!r}")

        handler = HANDLERS[name]
        try:
            data = handler(args)
            out = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=1)
        except ToolError as exc:
            return self._finish(name, args, user_text, decision, started,
                                Result(name=name, ok=False, error=exc.message,
                                       risk=decision.risk, decision_reason=decision.reason))
        return self._finish(name, args, user_text, decision, started,
                            Result(name=name, ok=True, output=out, executed=True,
                                   risk=decision.risk, decision_reason=decision.reason))

    def _finish(self, name, args, user_text, decision, started, result: Result) -> Result:
        result.duration_s = round(time.perf_counter() - started, 4)
        self.audit.record(
            name or "?", args, user_text=user_text, risk=decision.risk,
            allowed=decision.allowed, confirm_needed=result.needs_confirmation,
            executed=result.executed, ok=result.ok, error=result.error,
            output=result.output, duration_s=result.duration_s,
        )
        return result
