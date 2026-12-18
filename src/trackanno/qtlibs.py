"""Linux: find the X11 libraries Qt's xcb plugin needs but PyQt6 does not ship."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

# Sonames the Qt 6 xcb platform plugin links against.
XCB_LIBS = (
    "libxcb.so.1",
    "libX11-xcb.so.1",
    "libxcb-cursor.so.0",
    "libxcb-icccm.so.4",
    "libxcb-image.so.0",
    "libxcb-keysyms.so.1",
    "libxcb-render-util.so.0",
    "libxcb-randr.so.0",
    "libxcb-shape.so.0",
    "libxcb-sync.so.1",
    "libxcb-xfixes.so.0",
    "libxcb-xkb.so.1",
    "libxkbcommon.so.0",
    "libxkbcommon-x11.so.0",
)

CONDA_PACKAGES = (
    "xcb-util-cursor xcb-util xcb-util-wm xcb-util-keysyms xcb-util-image "
    "xcb-util-renderutil libxkbcommon xorg-libx11 libxcb"
)

ENV_PREFIX = "TRACKANNO_QT_LIBS"


def libs_prefix() -> Path:
    """The conda prefix holding the libraries: $TRACKANNO_QT_LIBS, or qt-libs in the state folder."""
    override = os.environ.get(ENV_PREFIX)
    if override:
        return Path(override).expanduser()
    from .project import _state_dir

    return _state_dir() / "qt-libs"


def missing_libs() -> list[str]:
    missing = []
    for name in XCB_LIBS:
        try:
            ctypes.CDLL(name)
        except OSError:
            missing.append(name)
    return missing


def _uses_xcb() -> bool:
    platform = os.environ.get("QT_QPA_PLATFORM", "")
    if platform:
        return "xcb" in platform
    return os.environ.get("XDG_SESSION_TYPE") != "wayland"


def ensure_qt_libs() -> None:
    """Restart with the libraries on the search path, or say how to install them.

    The loader reads LD_LIBRARY_PATH only at process start, hence the restart.
    """
    if not sys.platform.startswith("linux") or not _uses_xcb():
        return
    missing = missing_libs()
    if not missing:
        return
    prefix = libs_prefix()
    lib_dir = str(prefix / "lib")
    search = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    if os.path.isdir(lib_dir) and lib_dir not in search:
        env = {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join([lib_dir, *search])}
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)
    print(
        f"trackanno: Qt needs system libraries that are missing: {', '.join(missing)}\n"
        "Install them once, with the system package manager or without root:\n"
        f"  conda create -y -p {prefix} -c conda-forge --override-channels {CONDA_PACKAGES}\n"
        "trackanno then finds them there by itself.",
        file=sys.stderr,
    )
