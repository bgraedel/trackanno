"""A trace of the last run that did not exit normally, shown at the next start."""

from __future__ import annotations

import atexit
import faulthandler
import json
import os
import socket
import time
from pathlib import Path

FREE_RAM_MIN_GB = 1.0      # check_free_ram stops a job below this
NOTE_EVERY_S = 2.0         # the running step is written at most this often
LAST_CRASH = "last-crash.log"
GB = 1024 ** 3

previous: str | None = None    # the report start() found, for the GUI to show
_note: Path | None = None
_log = None                    # kept open: faulthandler writes to it as the process dies
_noted = ("", 0.0)


def _folder() -> Path:
    from .project import _state_dir

    return _state_dir()


def start() -> str | None:
    """Log native crashes and note the running step; returns the report of an unclean exit."""
    global previous, _note, _log
    if _note is not None:
        return None
    folder = _folder()
    folder.mkdir(parents=True, exist_ok=True)
    previous = _report(folder)
    tag = f"{socket.gethostname()}-{os.getpid()}"
    _note = folder / f"running-{tag}.json"
    _log = open(folder / f"crash-{tag}.log", "w", encoding="utf-8")
    faulthandler.enable(_log, all_threads=True)
    note("started")
    atexit.register(_exited)
    return previous


def _exited() -> None:
    faulthandler.disable()
    _log.close()
    _note.unlink(missing_ok=True)
    Path(_log.name).unlink(missing_ok=True)


def note(step: str, done: int | None = None, total: int | None = None) -> None:
    """Record the running step: at once for a new step, else every few seconds."""
    global _noted
    if _note is None:
        return
    now = time.monotonic()
    if step == _noted[0] and now - _noted[1] < NOTE_EVERY_S:
        return
    _noted = (step, now)
    import psutil

    ram = psutil.virtual_memory()
    state = {
        "time": time.strftime("%Y-%m-%d %H:%M"),
        "step": step.strip(), "done": done, "total": total,
        "ram_used_gb": round((ram.total - ram.available) / GB, 1),
        "ram_total_gb": round(ram.total / GB, 1),
        "ram_trackanno_gb": round(psutil.Process().memory_info().rss / GB, 1),
    }
    try:
        _note.write_text(json.dumps(state), encoding="utf-8")
    except OSError:
        pass


def _report(folder: Path) -> str | None:
    """Describe this host's runs whose note outlived them, and clear their files."""
    import psutil

    host = socket.gethostname()
    lines = []
    for path in sorted(folder.glob(f"running-{host}-*.json")):
        head, _, pid = path.stem.rpartition("-")
        if head != f"running-{host}" or not pid.isdigit() or psutil.pid_exists(int(pid)):
            continue
        try:
            s = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            s = {}
        line = f"trackanno did not close normally ({s.get('time', 'time unknown')})."
        if s.get("step"):
            count = f", {s['done']} of {s['total']}" if s.get("total") else ""
            line += f"\nLast step: {s['step']}{count}."
        if s.get("ram_total_gb"):
            line += (f"\nRAM in use: {s['ram_used_gb']} of {s['ram_total_gb']} GB, "
                     f"{s['ram_trackanno_gb']} GB by trackanno.")
        stack = folder / f"crash-{host}-{pid}.log"
        if stack.exists() and stack.stat().st_size:
            stack.replace(folder / LAST_CRASH)
            line += f"\nCrash stack: {folder / LAST_CRASH}"
        stack.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        lines.append(line)
    return "\n\n".join(lines) or None


def check_free_ram(where: str) -> None:
    """Raise MemoryError when free RAM is below ``FREE_RAM_MIN_GB``."""
    import psutil

    free = psutil.virtual_memory().available / GB
    if free < FREE_RAM_MIN_GB:
        raise MemoryError(f"{free:.1f} GB of RAM free {where}; stopped")
