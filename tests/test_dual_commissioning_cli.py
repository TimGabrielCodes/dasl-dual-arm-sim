"""Offline commissioning switch tests. No controller or leader connections."""
import pytest
import physical_loop_harness as H
from test_late_recovery import ENABLED as RECOVERY

app = H.phys
FLAG = ["--commission-dual"]


@pytest.fixture
def profile(monkeypatch):
    monkeypatch.setenv("DASL_DRY_RUN", "0")
    for key, value in dict(
        ARM_MODE="both", ACTIVE_ARMS=("left", "right"), DRY_RUN=False,
        WORKSPACE_MODE="commissioning", TIMING_POLICY="our_20ms_budget",
        SPEED_MM_S=20, ACCEL_MM_S2=100, JOINT_SPEED_DEG_S=20,
        TRAVEL_MM=25, JOINT_TRAVEL_DEG=20, LEAD_MM=2,
    ).items():
        monkeypatch.setattr(app, key, value)


def test_explicit_only(profile, monkeypatch):
    assert app.dual_commissioning_requested([]) is False
    assert app.dual_commissioning_requested(FLAG) is True
    for args in (["--commission"], FLAG * 2):
        with pytest.raises(ValueError):
            app.dual_commissioning_requested(args)
    monkeypatch.delenv("DASL_DRY_RUN")
    with pytest.raises(ValueError):
        app.dual_commissioning_requested(FLAG)


@pytest.mark.parametrize("key,value", [
    ("DRY_RUN", True), ("ARM_MODE", "left"), ("ARM_MODE", "right"),
    ("ACTIVE_ARMS", ("left",)), ("WORKSPACE_MODE", "rectangular"),
    ("TIMING_POLICY", "taeuk_gap_only"), ("LATE_RECOVERY", RECOVERY),
    ("SPEED_MM_S", 21), ("ACCEL_MM_S2", 101), ("JOINT_SPEED_DEG_S", 21),
    ("TRAVEL_MM", 26), ("JOINT_TRAVEL_DEG", 21), ("LEAD_MM", 2.1),
    ("LEAD_MM", float("nan")), ("SPEED_MM_S", 0),
])
def test_incompatible_profile_refused(profile, monkeypatch, key, value):
    monkeypatch.setattr(app, key, value)
    with pytest.raises(ValueError):
        app.dual_commissioning_requested(FLAG)


@pytest.mark.parametrize("args,expected", [([], False), (FLAG, True)])
def test_cli_selection_before_hardware(monkeypatch, args, expected):
    """Execute only the configuration prefix. Never load the hardware entry point."""
    import sys
    from pathlib import Path
    for key, value in dict(ARM="both", DRY_RUN="0", WORKSPACE="commissioning",
                           LATE_RECOVERY="0", TIMING_POLICY="our_20ms_budget",
                           SPEED_MM_S="20", ACCEL_MM_S2="100", JOINT_SPEED_DEG_S="20",
                           TRAVEL_MM="25", JOINT_TRAVEL_DEG="20", LEAD_MM="2").items():
        monkeypatch.setenv("DASL_" + key, value)
    monkeypatch.setattr(sys, "argv", [app.__file__, *args])
    prefix, separator, _ = Path(app.__file__).read_text().partition("class ProductionHardware")
    assert separator
    namespace = {"__name__": "__main__", "__file__": app.__file__}
    exec(compile(prefix, app.__file__, "exec"), namespace)
    assert namespace["TRANSMIT_ENABLED"] is expected
    assert namespace["ACTIVE_ARMS"] == ("left", "right")
