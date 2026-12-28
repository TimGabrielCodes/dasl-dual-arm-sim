"""Exercise real application startup selection without calling main or opening devices."""
import os
from pathlib import Path
import runpy
import pytest


def load(monkeypatch, arm, dry):
    folder = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    for key in tuple(os.environ):
        if key.startswith("DASL_"):
            monkeypatch.delenv(key)
    for key, val in dict(SPEED_MM_S=20, ACCEL_MM_S2=100, JOINT_SPEED_DEG_S=20,
                         TRAVEL_MM=25, JOINT_TRAVEL_DEG=20, LEAD_MM=2,
                         ARM=arm, DRY_RUN=dry).items():
        if val is not None:
            monkeypatch.setenv("DASL_" + key, str(val))
    return runpy.run_path(str(folder / "dual_cb06_cartesian_async.py"))


@pytest.mark.parametrize("arm", [None, "right", "left"])
@pytest.mark.parametrize("dry", [None, "1", "0"])
def test_actual_routing(monkeypatch, arm, dry):
    if arm is None and dry == "0":
        with pytest.raises(ValueError, match="explicit"):
            load(monkeypatch, arm, dry)
        return
    app = load(monkeypatch, arm, dry)
    selected = arm or "right"
    assert app["ACTIVE_ARMS"] == (selected,)
    assert app["TRANSMIT_ENABLED"] is (dry == "0")
    assert app["TRANSMIT_BY_ARM"] == {
        side: dry == "0" and side == selected for side in ("left", "right")}
    ips = {"left": "10.0.2.6", "right": "10.0.2.7"}
    assert app["IPS"] == ips
    calls = []
    app["command_backends"](app["TRANSMIT_ENABLED"], ips, calls.append, app["ACTIVE_ARMS"])
    assert calls == ([ips[selected]] if dry == "0" else [])


@pytest.mark.parametrize("arm,dry", [("both", "0"), ("both", "1"), ("", "0"),
                                    ("left", ""), ("right", "false"), ("right", "00")])
def test_invalid_selection_is_refused(monkeypatch, arm, dry):
    with pytest.raises(ValueError):
        load(monkeypatch, arm, dry)
