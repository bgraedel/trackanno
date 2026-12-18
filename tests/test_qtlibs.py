"""The Linux check for the X11 libraries Qt needs."""

from __future__ import annotations

import pytest

from trackanno import qtlibs


@pytest.fixture
def execs(monkeypatch, tmp_path):
    """A Linux machine missing a library; returns the restarts that were asked for."""
    monkeypatch.setattr(qtlibs.sys, "platform", "linux")
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.setenv(qtlibs.ENV_PREFIX, str(tmp_path))
    monkeypatch.setattr(qtlibs, "missing_libs", lambda: ["libxcb-cursor.so.0"])
    calls = []
    monkeypatch.setattr(qtlibs.os, "execve", lambda *a: calls.append(a))
    return calls


def test_other_platforms_are_left_alone(monkeypatch, capsys):
    monkeypatch.setattr(qtlibs.sys, "platform", "win32")
    monkeypatch.setattr(qtlibs, "missing_libs", lambda: pytest.fail("checked"))
    qtlibs.ensure_qt_libs()
    assert capsys.readouterr().err == ""


def test_missing_libs_print_the_install_command(execs, tmp_path, capsys):
    qtlibs.ensure_qt_libs()
    err = capsys.readouterr().err
    assert "libxcb-cursor.so.0" in err
    assert f"conda create -y -p {tmp_path}" in err
    assert not execs


def test_restarts_with_the_installed_libs(execs, tmp_path, monkeypatch):
    (tmp_path / "lib").mkdir()
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/lib")
    qtlibs.ensure_qt_libs()
    (_, _, env), = execs
    assert env["LD_LIBRARY_PATH"].split(qtlibs.os.pathsep) == [str(tmp_path / "lib"), "/opt/lib"]


def test_restarts_only_once(execs, tmp_path, monkeypatch, capsys):
    (tmp_path / "lib").mkdir()
    monkeypatch.setenv("LD_LIBRARY_PATH", str(tmp_path / "lib"))
    qtlibs.ensure_qt_libs()
    assert not execs
    assert "libxcb-cursor.so.0" in capsys.readouterr().err


@pytest.mark.parametrize("platform, checked", [
    ("offscreen", False), ("wayland", False), ("xcb", True), ("wayland;xcb", True),
])
def test_only_an_x11_window_needs_the_libs(execs, monkeypatch, capsys, platform, checked):
    monkeypatch.setenv("QT_QPA_PLATFORM", platform)
    qtlibs.ensure_qt_libs()
    assert bool(capsys.readouterr().err) is checked


def test_the_default_prefix_is_in_the_state_folder(monkeypatch, tmp_path):
    monkeypatch.delenv(qtlibs.ENV_PREFIX, raising=False)
    monkeypatch.setenv("TRACKANNO_STATE_DIR", str(tmp_path))
    assert qtlibs.libs_prefix() == tmp_path / "trackanno" / "qt-libs"
