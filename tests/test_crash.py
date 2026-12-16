from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

import trackanno
from trackanno import crash
from trackanno.config import load_config


def test_an_unclean_exit_is_reported_once(tmp_path, monkeypatch) -> None:
    state = {"time": "2026-12-16 14:02", "step": "m1  detect + track", "done": 312,
             "total": 500, "ram_used_gb": 14.9, "ram_total_gb": 16.0, "ram_trackanno_gb": 11.2}
    host = socket.gethostname()
    (tmp_path / f"running-{host}-123.json").write_text(json.dumps(state), encoding="utf-8")
    (tmp_path / f"crash-{host}-123.log").write_text("Windows fatal exception\n",
                                                    encoding="utf-8")
    alive = tmp_path / f"running-{host}-{os.getpid()}.json"
    other_host = tmp_path / "running-elsewhere-123.json"
    for path in (alive, other_host):
        path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: pid == os.getpid())

    report = crash._report(tmp_path)
    assert "Last step: m1  detect + track, 312 of 500." in report
    assert "RAM in use: 14.9 of 16.0 GB, 11.2 GB by trackanno." in report
    assert "fatal" in (tmp_path / crash.LAST_CRASH).read_text(encoding="utf-8")
    assert not (tmp_path / f"running-{host}-123.json").exists()
    assert alive.exists() and other_host.exists()
    assert crash._report(tmp_path) is None


def test_note_records_the_step(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(crash, "_note", tmp_path / "running-1.json")
    monkeypatch.setattr(crash, "_noted", ("", 0.0))
    crash.note("m1  detect + track", 3, 10)
    state = json.loads((tmp_path / "running-1.json").read_text(encoding="utf-8"))
    assert (state["step"], state["done"], state["total"]) == ("m1  detect + track", 3, 10)


def test_low_free_ram_stops_with_an_error(monkeypatch) -> None:
    crash.check_free_ram("at frame 0")
    monkeypatch.setattr(crash, "FREE_RAM_MIN_GB", 1e9)
    with pytest.raises(MemoryError, match="GB of RAM free at frame 0"):
        crash.check_free_ram("at frame 0")


@pytest.mark.parametrize(("device", "batch"), [("cpu", 1), ("0", 8)])
def test_only_a_gpu_batches_tiles(monkeypatch, device, batch) -> None:
    from trackanno.detect import tiling

    cfg = load_config(Path(trackanno.__file__).parent / "default_config.yaml")
    cfg.detection.batch, cfg.features.enabled = 8, False
    monkeypatch.setattr(tiling, "resolve_device", lambda wanted: device)
    detector = tiling.TiledDetector(cfg, model=SimpleNamespace())
    assert detector.batch == batch
