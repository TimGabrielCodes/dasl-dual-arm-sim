'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
import sys
import time
import numpy as np
from dasl_rb5_sim.control.direct_rb5.common import PERIOD, SIDES, StaleLeaderFrame, recording_timing, selected_sides
from dasl_rb5_sim.control.direct_rb5.controller import DirectLoop
from dasl_rb5_sim.control.direct_rb5.diagnostics import DiagnosticOutput, diagnostic_lines, stream_events
from dasl_rb5_sim.control.direct_rb5.geometry import HeadlessClearance
from dasl_rb5_sim.control.direct_rb5.profiles import ReferenceProfile, configured_limits, mounts, print_profile, upstream_settings, workspace_factory
from dasl_rb5_sim.control.direct_rb5.telemetry import ReadOnlyPair, check_observation, confirm_physical_startup, guard_unopened_bus, reviewed_history_view
from dasl_rb5_sim.control.direct_rb5.transport import PhysicalBackend, PhysicalLifecycle
from .configuration import real_config, repo_root
CONFIG = real_config()


def load_live(profile, leader_port=CONFIG["leader"]["port"], *,
              physical=False, workspace="rectangular",
              check_clearance=False):
    from dasl_rb5_sim._teleop.kinematics import RB5Model
    from dasl_rb5_sim._teleop.safety import Watch
    from dasl_rb5_sim._teleop.leader import LeaderFilter
    from dasl_rb5_sim.hardware.tcp_config import ARM_IPS, verified_offset
    from dasl_rb5_sim.hardware.reqdata_reader import CompleteChannel
    from dasl_rb5_sim.inputs.leader_hardware import HardwareLeaderSource, DualRBY1Leader
    from dasl_rb5_sim.inputs.virtual_leader import VirtualRBY1Arm, wrist_model, update_leader_filter
    from dasl_rb5_sim.adapters.workstation import MountedLeader
    root = repo_root()
    settings = upstream_settings(root)
    settings.mapping.lock_azimuth = False
    settings.mapping.frame_yaw_deg = 0.0
    limits = configured_limits(settings, profile)
    L, R = mounts(root / CONFIG["geometry"]["mounts"])
    if ARM_IPS != CONFIG["followers"]:
        raise ValueError("configured followers differ from calibrated endpoints")
    models = {s: RB5Model(verified_offset(s)) for s in SIDES}
    wrists = {s: wrist_model(s) for s in SIDES}
    filters = {s: LeaderFilter(settings.mapping.leader_deadband_mm,
                               settings.yaw.leader_deadband_deg,
                               settings.mapping.leader_filter_tau_s, PERIOD)
               for s in SIDES}
    def hand(side, p):
        return MountedLeader(
            VirtualRBY1Arm(side, settings, p.copy(), leader_filter=filters[side],
                           wrist=wrists[side]), p.copy(), R[side], leader_to_world=L)
    def idle(side, angles):
        update_leader_filter(filters[side], wrists[side], angles)
    clearance = (
        HeadlessClearance(
            R,
            joint_limits=settings.safety.joint_limit_deg,
        )
        if physical or check_clearance or workspace == "expanded"
        else None
    )
    return (settings, models, Watch(settings.safety), limits,
            workspace_factory(R, profile, workspace), hand, idle,
            ReadOnlyPair(CompleteChannel, ARM_IPS, physical=physical),
            HardwareLeaderSource(port_name=leader_port,
                bus_factory=lambda name: guard_unopened_bus(DualRBY1Leader(name))), clearance)


def live(profile, debug_hz=CONFIG["diagnostics"]["frequency_hz"], leader_port=CONFIG["leader"]["port"], *,
         arm="both", physical=False, workspace="rectangular",
         check_clearance=False, dual_send_gap_ms=None, record_timing=None,
         paired_dispatch=False, parallel_geometry=False, single_geometry_worker=False, ready=False, native_geometry=False):

    selected_sides(arm)

    if ready and (
        not isinstance(profile, ReferenceProfile)
        or not profile.expanded_workspace
        or profile.joint_travel_deg != CONFIG[
            "workspace"
        ]["expanded_joint_travel_max_deg"]
    ):
        raise ValueError(
            "Ready mode requires the configured expanded Tim envelope"
        )

    native_geometry = native_geometry or ready

    if native_geometry and (
        arm != "both"
        or parallel_geometry
        or single_geometry_worker
        or physical and not paired_dispatch
    ):
        raise ValueError(
            "Invalid native dual dispatch configuration"
        )

    if ready and (
        arm != "both"
        or workspace != "expanded"
        or parallel_geometry
        or single_geometry_worker
        or not check_clearance
        or physical and (
            not paired_dispatch
            or dual_send_gap_ms != CONFIG["timing"]["paired_send_gap_ms"]
        )
    ):
        raise ValueError("Invalid ready mode")
    if single_geometry_worker and (
        physical or parallel_geometry or not check_clearance
    ):
        raise ValueError(
            "single geometry worker is recording-only with clearance"
        )
    if paired_dispatch and (not physical or arm != "both"):
        raise ValueError("paired dispatch candidate requires physical dual mode")

    if record_timing is not None and (
        physical or arm != "both" or not check_clearance
        or not isinstance(profile, ReferenceProfile)
    ):
        raise ValueError(
            "custom recording timing requires Taeuk, both arms, clearance, no transmit"
        )

    record_period, record_deadline = recording_timing(record_timing)
    if dual_send_gap_ms is not None and (not physical or arm != "both"):
        raise ValueError("dual send gap requires physical dual-arm selection")

    if physical:
        print(
            f"REQUESTED PHYSICAL RUN | "
            f"Taeuk settings + MuJoCo | {arm}"
        )

    settings, models, watch, limits, ws, hand, idle, pair, leader, clearance = load_live(
        profile,
        leader_port,
        physical=physical,
        workspace=workspace,
        check_clearance=check_clearance,
    )
    if native_geometry:
        clearance.enable_native()

        print(
            f"Paired dispatch requested={paired_dispatch}, "
            f"dual gap ms={dual_send_gap_ms}",
            flush=True,
        )

    print_profile(profile, limits, physical=physical, workspace=workspace,
                  clearance=clearance is not None, settings=settings,
                  arm=arm, dual_send_gap_ms=dual_send_gap_ms,
                  record_timing=record_timing)
    print(f"Arm selection: {arm.upper()} | both followers monitored")
    loop = None
    parallel_guard = None
    lifecycle = None
    output = None
    worst = 0.
    record_cycles = record_nominal_misses = 0
    try:
        if ready:
            from .ready_pose import prepare, require

            pair.positioning = True

            if not physical:
                pair.start()
                pair.latest(wait=True)

                prepare(
                    pair,
                    clearance,
                    settings,
                    False,
                    None,
                )
                return

        if single_geometry_worker:
            from .geometry_workers import SingleWorkerGeometry
            parallel_guard = SingleWorkerGeometry(clearance)
            clearance = parallel_guard
            print(
                "Geometry: one dedicated serial sweep worker ready",
                flush=True
            )
        elif parallel_geometry:
            if arm != "both" or clearance is None:
                raise ValueError(
                    "parallel geometry requires both arms and clearance"
                )
            from .geometry_workers import ParallelGeometry
            parallel_guard = ParallelGeometry(clearance)
            clearance = parallel_guard
            print(
                "Geometry: three dedicated sweep workers ready",
                flush=True,
            )
        print(f"Opening RB-Y1 leader: {leader_port}", flush=True)
        leader.open()
        leader.start()
        first = leader.wait_first_frame(timeout_s=5.0)
        print(f"RB-Y1 connected: frame {first.seq}", flush=True)
        pair.start()
        startup = pair.latest(wait=True)

        if ready:
            preflight = DirectLoop(
                settings,
                models,
                watch,
                limits,
                startup,
                ws,
                hand,
                idle,
                profile=profile,
                arm=arm,
                workspace=workspace,
                clearance=clearance,
            )

            def released():
                if any(
                    preflight._check_frame(
                        leader.latest()
                    ).values()
                ):
                    raise RuntimeError(
                        "Release both clutches during positioning"
                    )

            released()

            targets = prepare(
                pair,
                clearance,
                settings,
                True,
                released,
            )

            if targets is None:
                print("Positioning cancelled")
                return

            preflight.close()
            pair.positioning = False

            def verify(obs):
                require(
                    {s: obs[s].q for s in SIDES},
                    targets,
                    CONFIG["startup"]["tolerance_deg"],
                )

            startup = pair.latest()
            verify(startup)
        if physical:
            review = pair.begin_collision_review()
            if ready:
                verify(review)
            retained = {s: o.collision_history for s, o in review.items()
                        if o.collision_history}
            if retained:
                print(f"[DIAG] Historical CB06 collision codes: {retained}")
                print("No current fault reported in the review snapshot.")

            # This preview is for read-only preflight only.
            # The session remains unacknowledged until ARM.
            startup = {
                side: reviewed_history_view(obs, obs.collision_history)
                for side, obs in review.items()
            }
        elif any(o.collision_history for o in startup.values()):
            startup = pair.recording_history_snapshot()
            print("[DIAG] Recording-only historical CB06 collision codes: "
                  + str({s: o.collision_history for s, o in startup.items()
                         if o.collision_history}))
            print("[DIAG] Historical codes retained; current faults and "
                  "history changes still rejected. No command channels.")
        # Complete read-only preflight before opening selected command channels.
        loop = DirectLoop(settings, models, watch, limits, startup,
                          ws, hand, idle, profile=profile, arm=arm,
                          workspace=workspace, clearance=clearance,
                          record_timing=record_timing)
        if physical:
            from dasl_rb5_sim._teleop.rb5 import RB5
            from dasl_rb5_sim.hardware.tcp_config import ARM_IPS
            # Enforce both controller and planner limits without changing pendant settings.
            pressed = loop._check_frame(leader.latest())
            if any(pressed.values()):
                raise RuntimeError("release both clutches before arming")
            clearance.validate(startup, {})
            if native_geometry:
                clearance.reference_gate.validate_pair({})
            if any(startup[s].robot_state != 1 for s in SIDES):
                raise RuntimeError("both followers must be idle before arming")
            print("Read-only arming preflight:")
            for side in SIDES:
                print(f"  {side.upper()} joints={np.round(startup[side].q,3)} "
                      f"FK residual={np.linalg.norm(loop.state[side].bias):.2f} mm")
            if not confirm_physical_startup(pair, review):
                print("Teleop cancelled after ready check" if ready else "Cancelled; no hardware commands sent.")
                return

            refreshed = pair.latest()
            if ready:
                verify(refreshed)
            for side in SIDES:
                check_observation(side, refreshed[side], time.monotonic())
                if refreshed[side].robot_state != 1 or np.max(np.abs(refreshed[side].q-startup[side].q)) > .05:
                    raise RuntimeError(f"{side}: pose/state changed during operator confirmation")
            clearance.validate(refreshed, {})
            if native_geometry:
                clearance.reference_gate.validate_pair({})
            if any(loop._check_frame(leader.latest()).values()):
                raise RuntimeError("release both clutches before arming")
            backends = {s: PhysicalBackend(RB5(ARM_IPS[s], settings.servo), s)
                        for s in selected_sides(arm)}
            current = pair.latest()
            if ready:
                verify(current)
            for side in SIDES:
                check_observation(side, current[side], time.monotonic())
                if np.max(np.abs(current[side].q-startup[side].q)) > .05:
                    raise RuntimeError(f"{side}: pose changed during preflight")
            lifecycle = PhysicalLifecycle(
                arm,
                backends,
                clearance=clearance,
                joint_limits=settings.safety.joint_limit_deg,
            )
            loop = DirectLoop(settings, models, watch, limits, current,
                              ws, hand, idle, profile=profile, arm=arm, lifecycle=lifecycle,
                              workspace=workspace, clearance=clearance,
                              dual_send_gap_ms=dual_send_gap_ms)
            loop.paired_dispatch = paired_dispatch
            if paired_dispatch:
                print("Paired dispatch candidate: enabled; conservative serial fallback")
            if any(loop._check_frame(leader.latest()).values()):
                raise RuntimeError("clutch pressed during arming")
        print("===== DASL DIRECT PHYSICAL CARTESIAN TELEOP =====")
        print("Planner: Taeuk | transport: " + ("RB5 physical; Taeuk limits and MuJoCo geometry gates"
              if physical else "recording only | physical transmission DISABLED"))
        print("Ready pose verified" if ready else "Automatic ready-pose movement: DISABLED")
        for side in SIDES:
            st = loop.state[side]
            print(f"{side.upper()} measured joints: {np.round(startup[side].q, 3)}")
            print(f"  TCP offset (configured): {models[side].offset}")
            print(f"  FK residual: {np.linalg.norm(st.bias):.2f} mm")
        if arm == "both":
            print("Release both clutches, then operate either or both. Ctrl+C exits.", flush=True)
        else:
            print(f"Release both clutches, then use only the {arm.upper()} clutch. "
                  "Unselected clutch triggers a latched fault. Ctrl+C exits.", flush=True)
        from dasl_rb5_sim.inputs.leader_hardware import LeaderStaleError
        def latest_leader():
            try:
                return leader.latest()
            except LeaderStaleError as exc:
                if not physical:
                    raise
                raise StaleLeaderFrame(str(exc)) from exc

        output = DiagnosticOutput()
        next_tick = time.monotonic()
        next_status = next_tick
        while True:
            started = time.monotonic()
            before = loop.lifecycle.active.copy()
            before_sent = set(loop.last_send)
            before_interruptions = loop.interruption_count
            observations = {}
            try:
                observations = pair.latest()
                try:
                    frame = latest_leader()
                except StaleLeaderFrame as exc:
                    loop.pause_stale_leader(exc, observations)
                else:
                    loop.cycle(frame, observations, latest_leader,
                               latest_observations=pair.latest, cycle_started=started)
            except BaseException as exc:
                # Acquisition can fail before cycle() is entered.
                if loop.lifecycle.fault is None:
                    loop.last_gate = f"REJECTED: {exc}"
                    loop.last_proposed = {}
                    loop.last_pressed = None
                    loop.clearance_status = "NOT EVALUATED"
                    loop.rejected_cycles += 1
                    loop.lifecycle.trip(exc)
                if not isinstance(exc, KeyboardInterrupt):
                    now = time.monotonic()
                    if record_timing is not None:
                        elapsed = (now-started)*1000
                        worst = max(worst, elapsed)
                        record_cycles += 1
                        record_nominal_misses += int(elapsed > record_period*1000)
                    for line in diagnostic_lines(loop, observations, now,
                                                 (now-started)*1000):
                        output.offer(line)
                    output.offer(f"[DIAG] FAULT: {exc}")
                raise
            now = time.monotonic()
            elapsed = (now-started)*1000
            worst = max(worst, elapsed)

            if record_timing is not None:
                record_cycles += 1
                record_nominal_misses += int(elapsed > record_period*1000)

            for event in stream_events(before, loop, before_sent):
                output.offer(event)
            if loop.interruption_count != before_interruptions:
                output.offer(f"[DIAG] HOLD: {loop.last_interruption}; "
                             "release both clutches after confirmed idle")
            if now >= next_status:
                for line in diagnostic_lines(loop, observations, now, elapsed):
                    output.offer(line)
                next_status = now + 1.0/debug_hz
            # Never catch up missed cycles with a burst of records.
            if record_timing is None:
                next_tick = max(next_tick + PERIOD, now)
            else:
                next_tick = max(started + record_period, now)
            time.sleep(max(0., next_tick - time.monotonic()))
    except KeyboardInterrupt:
        print("Operator stopped.", flush=True)
    finally:
        original_error = sys.exc_info()[1]
        cleanup_errors = []
        if lifecycle is not None:
            try:
                lifecycle.shutdown(lambda: pair.latest(for_shutdown=True))
                print("[DIAG] Selected physical stops acknowledged; fresh idle verified.", flush=True)
            except BaseException as exc:
                cleanup_errors.append(str(exc))
                print(f"[DIAG] {exc}", file=sys.stderr, flush=True)
                if original_error is not None:
                    original_error.add_note(str(exc))
        for name, resource in (("loop", None if lifecycle is not None else loop), ("leader", leader), ("telemetry", pair),
                               ("diagnostics", output), ("geometry workers", parallel_guard)):
            if resource is None:
                continue
            try:
                result = resource.close()
                if result is False:
                    raise RuntimeError("close did not complete")
            except Exception as exc:
                message = f"{name} cleanup: {exc}"
                cleanup_errors.append(message)
                print(f"[DIAG] {message}", file=sys.stderr, flush=True)
                if original_error is not None:
                    original_error.add_note(message)
        submitted = sum(b.counts["send"] for b in lifecycle.backends.values()) if lifecycle else 0
        if loop is not None:
            print(f"[DIAG] SHUTDOWN SUMMARY: approved={loop.commands} "
                  f"rejected_cycles={loop.rejected_cycles} transmitted={submitted} "
                  f"cycle_max={worst:.2f} ms dropped_status_lines={output.dropped if output else 0}",
                  flush=True)
        if record_timing is not None and loop is not None:
            print(
                f"[DIAG] RECORD TIMING: "
                f"period={record_period*1000:g} ms "
                f"gap_threshold={record_deadline*1000:g} ms "
                f"cycles={record_cycles} "
                f"nominal_overruns={record_nominal_misses} "
                f"max_cycle_ms={worst:.2f} "
                f"record_gaps={loop.record_gap_count} "
                f"gaps_over_threshold={loop.record_gap_misses} "
                f"max_record_gap_ms={loop.record_gap_max_s*1000:.2f}",
                flush=True
            )
        print(f"Physical servo submissions reported successful: {submitted}", flush=True)
        if cleanup_errors and original_error is None:
            raise RuntimeError("; ".join(cleanup_errors))
