"""Offline policy tests with deterministic supervisor time. No controller I/O."""
import time
import pytest
import physical_loop_harness as H
from dasl_rb5_sim.control import dual_workers
from test_dual_arm_mode import _script, _press_both, _release_both, _interrupt, ENABLED_RECOVERY

app = H.phys


def preview(monkeypatch, *, misses=(), gaps=(), collision=False, release=False, overrun=False,
            policy="our_20ms_budget", delay=0., trace=None, dry=True, transmit=False):
    ctx = H.Context()
    original = app.ProposalBoard.collect
    pair = app.GeometryGate.validate_pair
    state = dict(n=0, frozen=False)
    trace = [] if trace is None else trace
    publish = app.ArmWorker.publish
    plan = app.plan_candidate
    increment = app.held_target_increment
    def record_publish(worker, snapshot):
        state["early"] = snapshot.hold_only
        if snapshot.hold_only:
            trace.append("early")
        return publish(worker, snapshot)
    def record_plan(*args, **kwargs):
        trace.append("unexpected plan" if state["early"] else "plan")
        return plan(*args, **kwargs)
    def frozen(*args, **kwargs):
        state["frozen"] = True
        return increment(*args, **kwargs)
    # Model supervisor and worker time together. Keep all wall-time tests separate.
    class Clock:
        now = 1.
        def monotonic(self):
            return self.now
        def sleep(self, delay):
            if abs(delay-.020)<1e-6 and state['n']+1 in gaps:
                delay += .014
            self.now += delay
            time.sleep(.003)
    clock = Clock()
    def collect(board, cycle, sides, timeout):
        state['frozen'] = False
        props = original(board, cycle, sides, timeout)
        if any(k=='approved' for k, _ in ctx.events):
            state['n'] += 1
            if state['n'] in misses:
                raise app.WorkerTimeout(cycle, ['left'])
        return props
    def validate(gate, dq):
        trace.append("hold check" if state["frozen"] else "advance check")
        if state["n"] == 1 and not state["frozen"]:
            clock.now += delay
        if state["frozen"]:
            if collision:
                raise RuntimeError('paired frozen collision')
            if overrun:
                clock.now += .021
        return pair(gate,dq)
    script = _script(_release_both(3), _press_both(34), _interrupt())
    frame_for = script.frame_for
    def frame(i):
        f = frame_for(i)
        if release and state['frozen']:
            f.raw_left = 0
        return f
    script.frame_for = frame
    monkeypatch.setattr(app.ArmWorker, 'publish', record_publish)
    monkeypatch.setattr(app, 'plan_candidate', record_plan)
    monkeypatch.setattr(app, 'held_target_increment', frozen)
    monkeypatch.setattr(app, 'DRY_RUN', dry)
    monkeypatch.setattr(app, 'LATE_RECOVERY', ENABLED_RECOVERY)
    monkeypatch.setattr(app, 'time', clock)
    monkeypatch.setattr(dual_workers, "time", clock)
    monkeypatch.setattr(app.ProposalBoard,'collect',collect)
    monkeypatch.setattr(app.GeometryGate,'validate_pair',validate)
    out = H.run_physical(script,ctx=ctx,arm='both',transmit=transmit,timing_policy=policy,monkeypatch=monkeypatch)
    assert not ctx.commands and not ctx.created_backends
    assert all(not e['transmitted'] for e in out.of('approved'))
    return out


@pytest.mark.parametrize('options', [dict(misses=(1,)),dict(gaps=(1,)),dict(gaps=(1,2))])
def test_pair_holds_only_last_approved_positions_and_recovers(monkeypatch,options):
    out=preview(monkeypatch,**options)
    assert out.error is None, out.error
    held=out.of('late_hold')
    assert len(held)==2*len(next(iter(options.values())))
    approved=out.of('approved')
    assert {e['side'] for e in held}=={'left','right'}
    for e in held:
        same=[r['target'] for r in approved if r['side']==e['side']]
        assert same[0]==same[1]==e['target']
        assert any(t!=same[0] for t in same[2:])


@pytest.mark.parametrize('kind',['misses','gaps'])
def test_third_late_ends_run(monkeypatch,kind):
    out=preview(monkeypatch,**{kind:(1,2,3)})
    assert '3 consecutive late' in str(out.error)
    assert len(out.of('late_hold'))==(4 if kind=='gaps' else 0)


def test_held_pair_must_pass_joint_clearance(monkeypatch):
    out=preview(monkeypatch,gaps=(1,),collision=True)
    assert not out.of('late_hold')
    assert 'paired frozen collision' in str(out.of('rejected'))


def test_release_during_hold_prevents_resend(monkeypatch):
    out=preview(monkeypatch,gaps=(1,),release=True)
    assert out.error is None and out.of('approved')
    assert not out.of('late_hold')


def test_hold_cannot_exceed_budget(monkeypatch):
    out=preview(monkeypatch,gaps=(1,),overrun=True)
    assert '20 ms cycle budget' in str(out.error)
    assert not out.of('late_hold')

def test_already_late_skips_planning_and_checks_pair_once(monkeypatch):
    trace = []
    out = preview(monkeypatch, gaps=(1,), policy="taeuk_gap_only", trace=trace)
    assert out.error is None, out.error
    assert trace.count("early") == 2 and "unexpected plan" not in trace
    assert trace.count("hold check") == 1 and len(out.of("late_hold")) == 2
    assert trace.count("plan") > 2


def test_gap_crossed_during_validation_freezes_then_resumes(monkeypatch):
    out = preview(monkeypatch, delay=.028, policy="taeuk_gap_only")
    assert out.error is None, out.error
    assert len(out.of("late_hold")) == 2
    for side in ("left", "right"):
        targets = [e["target"] for e in out.of("approved") if e["side"] == side]
        assert targets[0] == targets[1] and any(t != targets[0] for t in targets[2:])


def test_strict_still_aborts_28_ms_cycle(monkeypatch):
    out = preview(monkeypatch, delay=.028)
    assert "20 ms cycle budget" in str(out.error)
    assert not out.of("late_hold")


@pytest.mark.parametrize("dry,transmit", [(False, False), (True, True)])
def test_dual_gap_preview_requires_explicit_dry_and_no_transmission(monkeypatch, dry, transmit):
    out = preview(monkeypatch, policy="taeuk_gap_only", dry=dry, transmit=transmit)
    assert "not available with DASL_ARM=both" in str(out.error)
