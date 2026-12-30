'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
from copy import copy, deepcopy
from dataclasses import dataclass, replace
import threading
from types import SimpleNamespace
import numpy as np
from dasl_rb5_sim.control.direct_rb5.common import PERIOD, SIDES, selected_sides
from dasl_rb5_sim.control.direct_rb5.controller import DirectLoop
from dasl_rb5_sim.control.direct_rb5.profiles import OperatingProfile, configured_limits, workspace_factory
from dasl_rb5_sim.control.direct_rb5.telemetry import Observation
from dasl_rb5_sim.control.direct_rb5.transport import CommissionedEnvelope, PhysicalLifecycle


def reference_fixture_settings():
    """Regression-only fixture. Never used as a fallback to the actual YAML."""
    return SimpleNamespace(servo=SimpleNamespace(period_s=PERIOD),
        mapping=SimpleNamespace(speed_mm_s=250., speed_tangential_mm_s=360.,
            accel_mm_s2=2500., lead_per_step=2., max_lag_mm=10.),
        yaw=SimpleNamespace(speed_deg_s=15., range_deg=90., max_lag_deg=5.),
        safety=SimpleNamespace(joint_speed_deg_per_cycle=[1.5]+[1.2]*5,
            max_gap_s=.03, max_late_cycles=3, max_leader_fails=3,
            joint_limit_deg=[360.]*6, j5_slow_deg=20., j5_stop_deg=10.,
            shoulder_slow_mm=50., shoulder_stop_mm=20., elbow_slow_deg=20.,
            elbow_stop_deg=10., joint_limit_slow_deg=15., joint_limit_stop_deg=10., min_speed_scale=.1))


class SimulationHarness:
    def setup_profile(self, profile, settings_template=None, direction="x", *, arm="both", workspace="commissioning", dual_send_gap_ms=None):
        from dasl_rb5_sim._teleop.kinematics import RB5Model, zyx_from_rot
        from dasl_rb5_sim._teleop.safety import Watch
        from dasl_rb5_sim.hardware.tcp_config import verified_offset
        from dasl_rb5_sim.hardware.cb06_health import assess_cb06
        self.now = 10.
        self.seq = 0
        self.models = {s: RB5Model(verified_offset(s)) for s in SIDES}
        # Recorded starting joints, with synthetic matching CB06 packets.
        q = {"left": [197.32, -63.52, -79.95, 52.77, -31.8, 247.95],
             "right": [153.62, 65.97, 81.43, -66.68, 154.57, 1.5]}
        self.obs = {}
        for s in SIDES:
            j = np.asarray(q[s])
            p, r = self.models[s].tcp(j)
            d = SimpleNamespace(jnt_ang=j, jnt_ref=j, real_vs_simulation_mode=0,
                init_state_info=6, is_freedrive_mode=0, collision_detect_onoff=1,
                op_stat_collision_occur=0, op_stat_self_collision=0, op_stat_sos_flag=0,
                op_stat_ems_flag=0, op_stat_soft_estop_occur=0, default_speed=.1, robot_state=1)
            self.obs[s] = Observation(j, np.r_[p, zyx_from_rot(r)], self.now, assess_cb06(d, active=False))
        # Fixture only, not a replacement for the real configuration.
        cfg = SimpleNamespace(servo=SimpleNamespace(period_s=PERIOD),
            mapping=SimpleNamespace(speed_mm_s=100., speed_tangential_mm_s=100.,
                accel_mm_s2=250., lead_per_step=5., max_lag_mm=10.),
            yaw=SimpleNamespace(speed_deg_s=15., range_deg=90., max_lag_deg=5.),
            safety=SimpleNamespace(joint_speed_deg_per_cycle=[1.5]*6, joint_limit_deg=[360.]*6,
                max_gap_s=.03, max_late_cycles=3, max_leader_fails=3,
                j5_slow_deg=20., j5_stop_deg=10., shoulder_slow_mm=50.,
                shoulder_stop_mm=20., elbow_slow_deg=20., elbow_stop_deg=10.,
                joint_limit_slow_deg=15., joint_limit_stop_deg=10., min_speed_scale=.1))
        if settings_template is not None:
            cfg = deepcopy(settings_template)
        lim = configured_limits(cfg, profile)
        class Range:
            def __init__(self, p): self.p = p.copy()
            def clamp(self, p):
                d = p - self.p
                n = np.linalg.norm(d)
                return self.p + d * min(1., profile.travel_mm / max(n, 1e-12))
        class Hand:
            # Synthetic leader Cartesian displacement in mm; upstream clutch.
            def __init__(self, p, sign):
                from dasl_rb5_sim._teleop.leader import Clutch
                self.clutch = Clutch()
                self.p, self.sign, self.origin = p, sign, None
                if direction == "vertical":
                    self.direction = np.array([0.,0.,1.])
                elif direction == "tangential":
                    r = np.hypot(p[0],p[1])
                    if r <= 1e-9: raise ValueError("undefined tangent at base origin")
                    self.direction = np.array([-p[1],p[0],0.])/r
                else:
                    self.direction = None
            def update(self, angle, raw):
                _, event = self.clutch.update(raw)
                if event == "engaged": self.origin = angle.copy()
                if self.origin is None: return self.p.copy()
                delta = self.sign * (angle[:3] - self.origin[:3]) * 10.
                return self.p + (delta if self.direction is None else self.direction*delta[0])
        rotations = {
            "left": np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]]),
            "right": np.array([[0.,0.,-1.],[1.,0.,0.],[0.,-1.,0.]])}
        factory = workspace_factory(rotations, profile, workspace) if workspace == "rectangular" else lambda s,p: Range(p)
        self.loop = DirectLoop(cfg, self.models, Watch(cfg.safety), lim, self.obs,
            factory, lambda s,p: Hand(p, 1 if s == "left" else -1),
            lambda *a: None, profile=profile, arm=arm, clock=lambda: self.now, workspace=workspace,
            dual_send_gap_ms=dual_send_gap_ms)

    def frame(self, l=False, r=False, movement=0.):
        self.seq += 1
        a = np.zeros((2,7))
        a[:,0] = movement
        return SimpleNamespace(q=a, raw_left=256*int(l), raw_right=256*int(r),
            clutch_left=l, clutch_right=r, seq=self.seq, t_mono=self.now)

    def step(self, l=False, r=False, movement=0., **kw):
        self.loop.cycle(self.frame(l,r,movement), self.obs, **kw)

    def activate(self, l=True, r=True):
        self.step()
        self.step(l,r)
        self.step(l,r)
        self.step(l,r,.1)

    def physical_fixture(self, arm, profile=None, settings=None, *, dual_send_gap_ms=None):
        """Synthetic-only commissioning fixture; no real controller or file."""
        profile = profile or OperatingProfile()
        self.setup_profile(profile, settings, arm=arm,
                           dual_send_gap_ms=dual_send_gap_ms)
        # Test-only envelope around synthetic measured joints. NEVER exported.
        spec = {
            "schema": 1, "approval_id": "MOCK TEST ONLY",
            "arms": {s: {"ip": ip, "q_min_deg": (self.obs[s].q-30).tolist(),
                        "q_max_deg": (self.obs[s].q+30).tolist()}
                     for s,ip in (("left","10.0.2.6"),("right","10.0.2.7"))},
            "modes": {arm: dict(radial_mm_s=250., tangential_mm_s=360.,
                        accel_mm_s2=2500., joint_speed_deg_s=[75,60,60,60,60,60],
                        lead_mm=14.4, travel_mm=25., joint_travel_deg=20.,
                        speed_bar_max=.1)}
        }
        class MockPhysical:
            def __init__(self):
                self.counts = dict(begin=0, send=0, stop=0)
                self.stop_event = threading.Event()
                self.fail = False
            def begin_streaming(self):
                self.counts["begin"] += 1
            def send_servo(self, xyz, rpy):
                if self.fail:
                    raise RuntimeError("mock submission failure")
                self.counts["send"] += 1
            def check_errors(self):
                pass
            def request_stop(self):
                self.counts["stop"] += 1
                self.stop_event.set()
        self.obs = {s: replace(o, q_ref=o.q.copy(), tcp_ref=o.tcp.copy())
                    for s,o in self.obs.items()}
        self.envelope_data = spec
        self.mock_backends = {s:MockPhysical() for s in selected_sides(arm)}
        self.loop.lifecycle = PhysicalLifecycle(arm, self.mock_backends,
                        CommissionedEnvelope(spec, arm, profile), clock=lambda: self.now)
        # Mock clearance explicitly; the real scene is not bundled with tests.
        self.mock_clearance_calls = []
        self.loop.clearance = SimpleNamespace(validate=lambda obs, inc: self.mock_clearance_calls.append(tuple(inc)))
        return self.loop.lifecycle

    def physical_step(self, left=False, right=False, movement=0.):
        frame = self.frame(left,right,movement)
        self.loop.cycle(frame, self.obs, latest=lambda:frame, latest_observations=lambda:self.obs)

    def activate_physical(self, arm):
        clutches = tuple(s in selected_sides(arm) for s in SIDES)
        self.physical_step()
        self.physical_step(*clutches)
        self.physical_step(*clutches)
        self.physical_step(*clutches,.1)
        self.physical_step(*clutches,.1)  # First validated submission follows startup.

    def advance_feedback_clock(self, dt):
        self.now += dt
        self.obs = {side: replace(obs, received=self.now) for side,obs in self.obs.items()}
