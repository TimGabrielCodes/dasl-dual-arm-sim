'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
from dataclasses import dataclass, replace
import time
from types import SimpleNamespace
import numpy as np
from dasl_rb5_sim.control.direct_rb5.common import PERIOD, SIDES, selected_sides
from dasl_rb5_sim.control.direct_rb5.geometry import HeadlessClearance
from dasl_rb5_sim.control.direct_rb5.profiles import mounts, reference_at_speed, reference_profile, upstream_settings, workspace_label
from dasl_rb5_sim.control.direct_rb5.telemetry import Observation
from dasl_rb5_sim.validation.direct_rb5.harness import SimulationHarness
from dasl_rb5_sim.control.direct_rb5.configuration import real_config, repo_root


class BenchmarkSuite:
    @staticmethod
    def benchmark_reference(profile, speeds, cycles, settings, *, arm="both", workspace="commissioning"):
        """Offline directional sweep: actual upstream watch/limits and real planner.

        Equal numbers of vertical and tangential cycles per speed (within 1).
        The 25 mm test region intentionally caps the path length; measured peak
        target speed can be lower than the selected speed ceiling.
        """
        from dasl_rb5_sim._teleop.kinematics import zyx_from_rot
        selected = selected_sides(arm)
        clutches = tuple(s in selected for s in SIDES)
        print("===== TAEUK UPSTREAM REFERENCE | OFFLINE ONLY =====")
        print("Source: external/rb5-lunchbox-packing/configs/{real,robot}.yaml")
        print(f"Upstream-selected radial={profile.speed_mm_s:g} mm/s; tangential={profile.tangential_speed_mm_s:g} mm/s")
        print(f"Acceleration={profile.accel_mm_s2:g} mm/s²; joint caps={np.round(profile.joint_caps_deg_s,3)} deg/s")
        print(f"Lead ceiling={profile.lead_mm:g} mm; workspace={workspace_label(profile, workspace)} / {profile.joint_travel_deg:g} deg")
        print(f"{cycles} timed cycles per speed | arm={arm} | 20 ms deadline | no hardware I/O")
        print("radial_cap tang_cap  median_ms  p95_ms  max_ms  late/total  peak_vert_L/R   peak_tang_L/R   records  faults")
        failed = False
        for speed in speeds:
            pr = reference_at_speed(profile, speed)
            times, records, faults = [], 0, 0
            peaks = {d:{s:0. for s in SIDES} for d in ("vertical","tangential")}
            # Exact requested sample count, balanced across the two directions.
            for direction, count in (("vertical", cycles//2), ("tangential", cycles-cycles//2)):
                for begin in range(0, count, 10):
                    fixture = SimulationHarness()
                    try:
                        fixture.setup_profile(pr, settings, direction=direction, arm=arm, workspace=workspace)
                        fixture.step()
                        fixture.step(*clutches)
                        fixture.step(*clutches)
                    except Exception as exc:
                        faults += 1
                        print(f"  {speed:g} {direction}: startup fixture rejected: {exc}", flush=True)
                        break
                    for i in range(min(10,count-begin)):
                        prev = {s:fixture.loop.state[s].target.copy() for s in SIDES}
                        fixture.now += PERIOD
                        for side in SIDES:
                            fixture.obs[side] = replace(fixture.obs[side], received=fixture.now)
                        started = time.perf_counter()
                        try:
                            # Demand an in-envelope displacement from the first
                            # motion cycle. This exercises acceleration and limiting,
                            # unlike a slow leader trace capped at 30 mm/s.
                            fixture.step(*clutches, .8*pr.travel_mm/10., enforce_deadline=False)
                        except RuntimeError as exc:
                            times.append((time.perf_counter()-started)*1000)
                            faults += 1
                            print(f"  {speed:g} {direction} burst {begin//10+1}: {exc}", flush=True)
                            break
                        times.append((time.perf_counter()-started)*1000)
                        for side in selected:
                            obs, st = fixture.obs[side], fixture.loop.state[side]
                            peaks[direction][side] = max(peaks[direction][side],
                                float(np.linalg.norm(st.target-prev[side])/PERIOD))
                            model = fixture.models[side]
                            dq = model.predict(obs.q, st.target-obs.tcp[:3], dyaw_deg=0.)
                            q = obs.q + dq
                            tcp, rot = model.tcp(q)
                            fixture.obs[side] = Observation(q, np.r_[tcp+st.bias,zyx_from_rot(rot)],
                                fixture.now, obs.health)
                    records += fixture.loop.commands
                    fixture.loop.close()
            a = np.asarray(times)
            late = int(np.sum(a > PERIOD*1000))
            pv, pt = peaks["vertical"], peaks["tangential"]
            if len(a):
                stats = f"{np.median(a):9.3f}  {np.percentile(a,95):6.3f}  {max(a):6.3f}"
            else:
                stats = "      n/a     n/a     n/a"
            print(f"{speed:10.1f} {pr.tangential_speed_mm_s:8.1f}  {stats}  "
                  f"{late:4d}/{len(a):<5d}  {pv['left']:6.1f}/{pv['right']:<6.1f}  "
                  f"{pt['left']:6.1f}/{pt['right']:<6.1f}  {records:7d}  {faults:6d}", flush=True)
            failed |= bool(faults or late or len(a)!=cycles or records!=len(selected)*cycles
                           or any(pv[s] <= 0. or pt[s] <= 0. for s in selected)
                           or any(pv[s] != 0. or pt[s] != 0. for s in SIDES if s not in selected))
        print("Benchmark result: " + ("REVIEW REQUIRED" if failed else "PASS"), flush=True)
        print("Peak target speeds can be below caps because of travel, acceleration and joint limits.")
        print("Physical servo commands sent: 0", flush=True)
        return int(failed)

    @staticmethod
    def benchmark(profile, speeds, cycles, *, arm="both", workspace="commissioning"):
        """Time real planner calls on the host using idealized offline feedback.

        Each 20-cycle burst starts from the same recorded poses. Updating synthetic
        feedback is outside the timed region. No follower sockets or leader ports.
        Deadline misses are counted from wall-clock time, without aborting the
        offline timing measurement. This is not a physical real-time certification.
        """
        from dasl_rb5_sim._teleop.kinematics import zyx_from_rot
        selected = selected_sides(arm)
        clutches = tuple(s in selected for s in SIDES)
        print("===== FIVE-PROFILE OFFLINE PLANNER BENCHMARK =====")
        print("Synthetic leader and follower samples; physical transmission DISABLED")
        print(f"Timed cycles per profile: {cycles} | arm={arm} | 20 ms deadline")
        print(f"Acceleration={profile.accel_mm_s2:g} mm/s² | joint cap={profile.joint_speed_deg_s:g} deg/s")
        print(f"Workspace={workspace_label(profile, workspace)} | joint travel={profile.joint_travel_deg:g} deg | lead={profile.lead_mm:g} mm")
        print("speed_mm/s  median_ms  p95_ms  max_ms  late/total  peak_L_mm/s  peak_R_mm/s  records  faults")
        failed = False
        for speed in speeds:
            pr = replace(profile, speed_mm_s=speed)
            times, peaks, records, faults = [], {s:0. for s in SIDES}, 0, 0
            for begin in range(0, cycles, 20):
                fixture = SimulationHarness()
                fixture.setup_profile(pr, arm=arm, workspace=workspace)
                fixture.step()
                fixture.step(*clutches)
                fixture.step(*clutches)
                for i in range(min(20, cycles-begin)):
                    # Increasing leader displacement; feedback follows the previous
                    # recorded target with the model, not a physical or dynamic sim.
                    previous = {s: fixture.loop.state[s].target.copy() for s in SIDES}
                    fixture.now += PERIOD
                    for side in SIDES:
                        obs = fixture.obs[side]
                        fixture.obs[side] = replace(obs, received=fixture.now)
                    started = time.perf_counter()
                    try:
                        fixture.step(*clutches, .1 + .06*i, enforce_deadline=False)
                    except RuntimeError as exc:
                        times.append((time.perf_counter()-started)*1000)
                        faults += 1
                        print(f"  {speed:g} mm/s burst {begin//20+1}: {exc}", flush=True)
                        break
                    times.append((time.perf_counter()-started)*1000)
                    for side in selected:
                        obs, st = fixture.obs[side], fixture.loop.state[side]
                        peaks[side] = max(peaks[side], float(np.linalg.norm(st.target-previous[side])/PERIOD))
                        model = fixture.models[side]
                        dq = model.predict(obs.q, st.target-obs.tcp[:3], dyaw_deg=0.)
                        q = obs.q + dq
                        tcp, rot = model.tcp(q)
                        fixture.obs[side] = Observation(q, np.r_[tcp+st.bias, zyx_from_rot(rot)],
                            fixture.now, obs.health)
                records += fixture.loop.commands
                fixture.loop.close()
            a = np.asarray(times)
            late = int(np.sum(a > PERIOD*1000))
            print(f"{speed:10.2f}  {np.median(a):9.3f}  {np.percentile(a,95):6.3f}  "
                  f"{max(a):6.3f}  {late:4d}/{len(a):<5d}  "
                  f"{peaks['left']:11.3f}  {peaks['right']:11.3f}  {records:7d}  {faults:6d}", flush=True)
            incomplete = (len(a) != cycles or records != len(selected)*cycles
                          or any(peaks[s] <= 0. for s in selected)
                          or any(peaks[s] != 0. for s in SIDES if s not in selected))
            if incomplete:
                print("  INCOMPLETE: unexpected selected-arm records or motion.", flush=True)
            failed |= bool(faults or late or incomplete)
        print("Benchmark result: " + ("REVIEW REQUIRED" if failed else "PASS"), flush=True)
        print("Physical servo commands sent: 0")
        return 1 if failed else 0

    @staticmethod
    def geometry_regression(*, native=False):
        """Exercise the installed headless collision model without network or serial I/O."""
        root = repo_root()
        _, rotations = mounts(root / real_config()["geometry"]["mounts"])
        guard = HeadlessClearance(rotations)

        if native:
            guard.enable_native()
        q = {"left": [197.32, -63.52, -79.95, 52.77, -31.8, 247.95],
             "right": [153.62, 65.97, 81.43, -66.68, 154.57, 1.5]}
        obs = {s: SimpleNamespace(q=np.array(q[s])) for s in SIDES}
        print("HEADLESS GEOMETRY REGRESSION — recorded poses; no hardware I/O")
        print(f"Existing collision pairs: {len(guard.gate.pairs)}")
        guard.validate(obs, {})

        if native:
            guard.reference_gate.validate_pair({})
        print("Measured state: clearance passed in the model")
        # Small joint increments for smoke/timing only, not actual servo targets.
        for size in (0.05, 0.2, 0.5):
            dq = np.array([size, 0., 0., 0., 0., 0.])
            times = []
            for _ in range(20):
                start = time.perf_counter()
                guard.validate(obs, {s:dq for s in SIDES})
                times.append((time.perf_counter()-start)*1000)
            print(f"dual sweep {size:g} deg: median={np.median(times):.3f} ms p95={np.percentile(times,95):.3f} ms max={max(times):.3f} ms")
        print("Geometry regression: passed at these recorded poses only.")
        # Integrated candidate with the real installed collision model but only
        # synthetic feedback and mock transports. Never open physical devices.
        cfg = upstream_settings(root)
        fixture = SimulationHarness()
        life = fixture.physical_fixture(
            "both", reference_profile(cfg, SimpleNamespace()), cfg,
            dual_send_gap_ms=50)
        fixture.loop.clearance = guard
        times, modes = [], []
        try:
            fixture.activate_physical("both")
            fixture.loop.paired_dispatch = True
            n = fixture.loop.commands
            for i in range(30):
                fixture.advance_feedback_clock(PERIOD)
                start = time.perf_counter()
                fixture.physical_step(True, True, .10+.05*np.sin(i*.12))
                times.append((time.perf_counter()-start)*1000)
                modes.append(fixture.loop.last_dispatch_mode)
                if modes[-1] == "paired" and fixture.loop.last_motion_profile["geom_calls"] != 1:
                    raise RuntimeError("paired path repeated geometry validation")
                # Ideal model feedback only (not a dynamic or physical simulation).
                from dasl_rb5_sim._teleop.kinematics import zyx_from_rot
                for side in SIDES:
                    o = fixture.obs[side]
                    dq = fixture.models[side].predict(
                        o.q_ref, fixture.loop.state[side].target-o.tcp_ref[:3], dyaw_deg=0.)
                    q = o.q_ref+dq
                    xyz, rot = fixture.models[side].tcp(q)
                    tcp = np.r_[xyz,zyx_from_rot(rot)]
                    fixture.obs[side] = replace(o,q=q,q_ref=q.copy(),tcp=tcp,tcp_ref=tcp.copy())
            if (fixture.loop.commands-n != 60 or "paired" not in modes
                    or life.fault or max(times) >= 50.):
                raise RuntimeError("paired geometry integration needs review")
            print(f"Paired integration: {modes.count('paired')}/30 paired cycles; "
                  f"p95={np.percentile(times,95):.3f} ms max={max(times):.3f} ms")
        finally:
            life.trip("offline integrated geometry test complete")
            for backend in life.backends.values():
                if not backend.stop_event.wait(1.):
                    raise RuntimeError("mock stop not observed")
        print("Physical servo commands sent: 0")


benchmark_reference = BenchmarkSuite.benchmark_reference
benchmark = BenchmarkSuite.benchmark
geometry_regression = BenchmarkSuite.geometry_regression
