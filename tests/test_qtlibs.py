"""The Linux check for the X11 libraries Qt needs."""

from __future__ import annotations

import pytest

from trackanno import qtlibs


@pytest.fixture
def linux(monkeypatch, tmp_path):
    monkeypatch.setattr(qtlibs.sys, "platform", "linux")
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)
    monkeypatch.delenv(qtlibs._ENV_TRIED, raising=False)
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


def test_missing_libs_print_the_install_command(linux, tmp_path, capsys):
    qtlibs.ensure_qt_libs()
    err = capsys.readouterr().err
    assert "libxcb-cursor.so.0" in err
    assert f"conda create -y -p {tmp_path}" in err
    assert not linux


def test_restarts_with_the_installed_libs(linux, tmp_path, monkeypatch):
    (tmp_path / "lib").mkdir()
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/lib")
    qtlibs.ensure_qt_libs()
    (_, _, env), = linux
    assert env["LD_LIBRARY_PATH"].split(qtlibs.os.pathsep) == [str(tmp_path / "lib"), "/opt/lib"]
    assert env[qtlibs._ENV_TRIED] == "1"


def test_restarts_only_once(linux, tmp_path, monkeypatch):
    (tmp_path / "lib").mkdir()
    monkeypatch.setenv(qtlibs._ENV_TRIED, "1")
    qtlibs.ensure_qt_libs()
    assert not linux


def test_offscreen_needs_no_x11(linux, monkeypatch, capsys):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    qtlibs.ensure_qt_libs()
    assert capsys.readouterr().err == ""
