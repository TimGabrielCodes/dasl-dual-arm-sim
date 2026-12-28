from dasl_rb5_sim.hardware.dual_arm_interlock import ArmStatus, DualArmInterlock


def states(now=100, left=False, right=False, **kwargs):
    return {
        side: ArmStatus(now, pressed, kwargs.get('controller_ok', True),
                        kwargs.get('leader_ok', True), kwargs.get('clearance_ok', True))
        for side, pressed in [('left', left), ('right', right)]
    }


def test_initially_disarmed():
    gate = DualArmInterlock()
    assert gate.evaluate(states(), now=100)[0] == {'left': False, 'right': False}


def test_independent_clutches_after_reset():
    gate = DualArmInterlock()
    assert gate.reset(states(), now=100)[0]
    assert gate.evaluate(states(left=True), now=100)[0] == {'left': True, 'right': False}
    assert gate.evaluate(states(right=True), now=100)[0] == {'left': False, 'right': True}


def test_any_arm_fault_latches_both():
    gate = DualArmInterlock()
    gate.reset(states(), now=100)
    both = states(left=True, right=True)
    both['right'] = ArmStatus(100, True, False, True, True)
    assert gate.evaluate(both, now=100)[0] == {'left': False, 'right': False}
    assert not gate.reset(states(left=True), now=100)[0]
    assert gate.reset(states(), now=100)[0]


def test_stale_telemetry_latches():
    gate = DualArmInterlock(max_age_s=.25)
    gate.reset(states(), now=100)
    assert gate.evaluate(states(left=True), now=100.3)[0] == {'left': False, 'right': False}


def test_clearance_failure_latches():
    gate = DualArmInterlock()
    gate.reset(states(), now=100)
    assert gate.evaluate(states(clearance_ok=False), now=100)[0] == {'left': False, 'right': False}
