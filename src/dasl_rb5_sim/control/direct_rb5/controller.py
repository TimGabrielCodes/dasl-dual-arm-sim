'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
from dataclasses import dataclass, replace
import time
from types import SimpleNamespace
import numpy as np
from dasl_rb5_sim.control.direct_rb5.common import EXPANDED_LOWER_MM, EXPANDED_UPPER_MM, MAX_AGE, MotionInterrupted, PERIOD, SIDES, StaleLeaderFrame, check_selected_clutches, configured_send_gap, recording_timing, selected_sides, vector
from dasl_rb5_sim.control.direct_rb5.planning import bounded_expanded_candidate, cycle_fk_model
from dasl_rb5_sim.control.direct_rb5.profiles import OperatingProfile
from dasl_rb5_sim.control.direct_rb5.telemetry import check_observation, reference_state
from dasl_rb5_sim.control.direct_rb5.transport import CoordinatedStop


class DirectLoop:
    """The same cycle for mocked regression and live read-only acquisition."""
    def __init__(self, settings, models, watch, limits, observations,
                 workspace_factory, hand_factory, idle_filter, *, profile=None, arm="both",
                 clock=time.monotonic, lifecycle=None, workspace="commissioning", clearance=None,
                 dual_send_gap_ms=None, record_timing=None):
        from dasl_rb5_sim.hardware.tcp_config import startup_bias
        self.clock = clock
        self.profile = profile if profile is not None else OperatingProfile()
        self.workspace_mode = workspace
        if workspace not in ("commissioning", "rectangular", "expanded"):
            raise ValueError("unknown workspace")
        if getattr(self.profile, "expanded_workspace", False) != (workspace == "expanded"):
            raise ValueError("profile/workspace expansion mismatch")
        if workspace == "expanded" and clearance is None:
            raise RuntimeError("expanded workspace requires MuJoCo clearance")
        self.clearance = clearance
        self.clearance_status = "NOT EVALUATED"
        self._geometry_cache = set()
        self.settings = settings
        self.models, self.watch, self.limits = models, watch, limits
        self._cycle_models = None
        self.max_submission_s = float(settings.safety.max_gap_s)
        self.max_gap_s = configured_send_gap(settings, arm, dual_send_gap_ms)
        self.max_late_cycles = int(settings.safety.max_late_cycles)
        if not np.isfinite(self.max_gap_s) or self.max_gap_s < PERIOD or self.max_late_cycles < 1:
            raise ValueError("invalid upstream send timing settings")
        self.last_motion_profile = dict(
            plan_s=0., geom_s=0., geom_calls=0,
            geom_max_dq=0., refresh_s=0., guarded=0
        )
        self.last_send = {}
        self.last_gap = {}
        self.last_send_pair_age = {}
        self.paired_dispatch = False
        self.last_dispatch_mode = "serial"
        # Prepared backend, no first servo submission yet. Old startup policy:
        # prepare after existing sends, plan on a subsequent fresh cycle.
        self.startup_anchors = {}
        from dasl_rb5_sim.safety.right_arm_supervisor import RejectionLatch, TelemetryWatchdog
        self.latches = {s: RejectionLatch() for s in SIDES}
        self.leader_watch = TelemetryWatchdog(MAX_AGE, settings.safety.max_leader_fails)
        self.late_cycles = 0
        self.hand_factory, self.idle_filter = hand_factory, idle_filter
        self.arm = arm
        self.selected = selected_sides(arm)
        self.lifecycle = lifecycle if lifecycle is not None else CoordinatedStop(arm=arm)

        if record_timing is not None and (
            self.lifecycle.physical or arm != "both" or clearance is None
        ):
            raise ValueError(
                "custom recording timing requires recording-only dual-arm clearance"
            )

        self.record_period_s, self.record_deadline_s = recording_timing(record_timing)
        self.record_timing_enabled = record_timing is not None
        self.record_last_send = {}
        self.record_gap_max_s = 0.
        self.record_gap_count = 0
        self.record_gap_misses = 0

        if tuple(self.lifecycle.selected) != self.selected:
            raise ValueError("lifecycle selection mismatch")
        if self.lifecycle.physical:
            if clearance is None:
                raise RuntimeError(
                    "physical mode requires MuJoCo clearance gate"
                )

            if (
                self.lifecycle.envelope is not None
                and self.lifecycle.envelope.workspace != workspace
            ):
                raise RuntimeError("physical workspace mismatch")
            self.lifecycle.observe(observations)
        self.state = {}
        self.commands = 0
        self.cycles = 0
        self.last_seq = None
        self.last_proposed = {}
        self.last_pressed = None
        self.last_gate = "n/a"
        self.rejected_cycles = 0
        self.interruption_count = 0
        self.last_interruption = None
        now = clock()
        for side in SIDES:
            o = observations[side]
            check_observation(side, o, now)
            q_ref, tcp_ref = reference_state(o, required=self.lifecycle.physical)
            p, rot = models[side].tcp(o.q)
            bias = startup_bias(side, p, rot, o.tcp[:3], o.tcp[3:])
            issue = watch.stop_reason(watch.margins(o.q, models[side]))
            if issue:
                raise RuntimeError(f"{side}: initial pose: {issue}")
            self.state[side] = SimpleNamespace(
                home_q=o.q.copy(), home=o.tcp[:3].copy(), bias=bias,
                target=tcp_ref[:3].copy(), rpy=tcp_ref[3:].copy(),
                previous=np.zeros(3), released=False, hand=None, goal=None,
                workspace=workspace_factory(side, o.tcp[:3]),
            )
            self._check_workspace(side, o.tcp[:3], "initial TCP")
            self._check_workspace(side, tcp_ref[:3], "initial reference TCP")
        self._check_clearance(observations, {})

    def _check_clearance(self, observations, increments):
        if self.clearance is None:
            if self.lifecycle.physical:
                raise RuntimeError("physical mode requires clearance gate")
            return
        # Cache only exact inputs within the current control cycle.
        # Any changed measured joint position or increment requires
        # a fresh MuJoCo geometry validation.
        cache_key = None
        if self.lifecycle.physical:
            cache_key = (
                tuple(
                    (side, vector(observations[side].q, 6).tobytes())
                    for side in SIDES
                ),
                tuple(
                    (side, vector(increments[side], 6).tobytes())
                    for side in SIDES if side in increments
                ),
            )
            if cache_key in self._geometry_cache:
                self.clearance_status = "CHECKED (exact-state reuse)"
                return

        self.clearance_status = "CHECKING"
        timing = self.last_motion_profile

        timing["geom_calls"] += 1

        timing["geom_max_dq"] = max(
            timing["geom_max_dq"],
            max(
                (float(np.max(np.abs(v)))
                 for v in increments.values()),
                default=0.
            )
        )

        started = time.perf_counter()

        try:
            self.clearance.validate(observations, increments)
            if cache_key is not None:
                self._geometry_cache.add(cache_key)
        except BaseException:
            self.clearance_status = "REJECTED"
            raise
        finally:
            timing["geom_s"] += time.perf_counter()-started

        self.clearance_status = "CHECKED (sampled model)"

    def _check_workspace(self, side, position, description, *, proposed=False):
        """Use exactly the planner's existing workspace, not new numeric bounds."""
        position = vector(position, 3)
        clamped = vector(self.state[side].workspace.clamp(position.copy()), 3)
        if np.linalg.norm(clamped-position) > 1e-6:
            error = MotionInterrupted if proposed and self.lifecycle.physical else RuntimeError
            workspace = self.state[side].workspace
            detail = ""
            world_offset = getattr(workspace, "world_offset", None)
            if callable(world_offset):
                actual = vector(world_offset(position), 3)
                allowed = vector(world_offset(clamped), 3)
                excess = actual - allowed
                detail = (f" | world XYZ={np.round(actual, 4)} mm"
                          f" | nearest allowed={np.round(allowed, 4)} mm"
                          f" | excess={np.round(excess, 4)} mm")
            raise error(f"{side}: {description} outside DASL workspace{detail}")

    def _check_feedback(self, side, obs):
        # A prepared arm has not moved yet. Stopping arms may still be
        # settling, but _poll_stops always requires the idle tolerance.
        following = self.lifecycle.physical and (
            side in self.last_send or
            side in self.lifecycle.stopping)
        check_observation(side, obs, self.clock(), active=following)

    def _interrupt(self, reason):
        """Reuse the old rejection latch; never restart while clutches are held."""
        if self.lifecycle.fault:
            raise RuntimeError(f"latched fault: {self.lifecycle.fault}")
        for side in self.selected:
            self.latches[side].reject([str(reason)])
            self.lifecycle.release(side)
            st = self.state[side]
            st.released = False
            st.hand = st.goal = None
            st.previous = np.zeros(3)
        self.startup_anchors.clear()
        self.last_send.clear()
        self.last_gap.clear()
        self.last_send_pair_age.clear()
        self.late_cycles = 0
        self.last_proposed = {}
        self.last_gate = f"HOLD (release both clutches after confirmed idle): {reason}"
        self.last_interruption = str(reason)
        self.interruption_count += 1
        self.rejected_cycles += 1

    def pause_stale_leader(self, reason, observations):
        """A stale leader never supplies a target or a clutch decision."""
        if not self.lifecycle.physical:
            raise RuntimeError(str(reason))
        self.last_pressed = None
        self.clearance_status = "NOT EVALUATED"
        self._interrupt(reason)
        try:
            # The originating observation can be old if a reread failed.
            # Never use it to certify idle. Poll only fresh samples and validate
            # all controller fields when both observations are still current.
            now = self.clock()
            ages = [now - observations[s].received for s in SIDES]
            if not all(np.isfinite(a) and a >= 0 for a in ages):
                raise RuntimeError("invalid controller timestamps during hold")
            if all(a <= MAX_AGE for a in ages):
                self.lifecycle.observe(observations)
                for side in SIDES:
                    self._check_feedback(side, observations[side])
            else:
                self.lifecycle._poll_stops(observations)
                if self.lifecycle.stop_errors:
                    raise RuntimeError(f"STOP NOT CONFIRMED: {self.lifecycle.stop_errors}")
            self.leader_watch.record_failure(str(reason))
            if self.leader_watch.faulted:
                raise RuntimeError(f"leader watchdog: {self.leader_watch.reason}")
        except BaseException as exc:
            self.last_gate = f"REJECTED: {exc}"
            self.lifecycle.trip(exc)
            raise

    def _wait_for_release(self, pressed, observations, latest):
        if not any(self.latches[s].latched for s in self.selected):
            return False
        # No motion while a stop is pending, including a peer stop. Check
        # actual feedback and zero-motion clearance before clearing the latch.
        margin_holds = []

        for side in SIDES:
            obs = observations[side]

            measured_hold = self._check_pose(
                side, obs, np.zeros(6),
                recovery_hold=True
            )

            q_ref, tcp_ref = reference_state(
                obs, required=True
            )

            reference_hold = self._check_pose(
                side,
                replace(obs, q=q_ref, tcp=tcp_ref),
                np.zeros(6),
                recovery_hold=True
            )

            if measured_hold:
                margin_holds.append(
                    f"{side} measured: {measured_hold}"
                )

            if reference_hold:
                margin_holds.append(
                    f"{side} reference: {reference_hold}"
                )

        self._check_clearance(observations, {})

        if margin_holds:
            # Keep both streams disabled. Continue monitoring
            # stop acknowledgement, health and collision geometry.
            self.last_gate = (
                "HOLD (joint stop margin; streams disabled; "
                "valid feedback and both clutches released required): "
                + "; ".join(margin_holds)
            )

            return True

        if not self.lifecycle.stopping and not any(pressed.values()):
            current = self._check_frame(latest())
            self.last_pressed = current.copy()
            check_selected_clutches(current, self.selected)
            if any(current.values()):
                self.last_gate = "HOLD (clutch changed before recovery confirmation)"
                return True
            for side in SIDES:
                self._check_feedback(side, observations[side])
            for side in self.selected:
                self.latches[side].observe_clutch(False)
                self._release(side, observations[side])
            self.last_gate = "HOLD (fresh idle and clutch release confirmed; ready for next press)"
        else:
            self.last_gate = "HOLD (waiting for both clutches released and confirmed idle)"
        return True

    def _verify_startup(self, side, obs, anchor):
        q_ref, _ = reference_state(obs, required=True)
        if (obs.robot_state != 1 or np.max(np.abs(obs.q-anchor[0])) > .05
                or np.max(np.abs(q_ref-anchor[1])) > .05):
            raise RuntimeError(f"{side}: pose/state changed before first submission")

    def _prepare_starting(self, sides, original, pressed, latest, latest_observations):
        """Preflight all new streams on one fresh paired snapshot before starting any."""
        sides = tuple(sides)
        if not sides or self._late(self.last_send):
            return

        def verify_clutches(stage):
            current = self._check_frame(latest())
            self.last_pressed = current.copy()
            check_selected_clutches(current, self.selected)
            if current != pressed:
                raise MotionInterrupted(f"clutch changed during {stage}")

        verify_clutches("stream preparation")
        fresh = latest_observations()
        self.lifecycle.observe(fresh)

        for peer in SIDES:
            self._check_feedback(peer, fresh[peer])

        # Validate both followers and controller references before either
        # stream begins. Never reuse a previous cycle's telemetry.
        anchors = {}
        references = {}

        for side in sides:
            q_ref, _ = reference_state(original[side], required=True)
            anchor = (original[side].q.copy(), q_ref.copy())

            self._verify_startup(side, fresh[side], anchor)
            self._check_pose(side, fresh[side], np.zeros(6))

            fresh_q_ref, tcp_ref = reference_state(
                fresh[side], required=True
            )
            self._check_pose(
                side,
                replace(fresh[side], q=fresh_q_ref, tcp=tcp_ref),
                np.zeros(6)
            )

            anchors[side] = (
                fresh[side].q.copy(),
                fresh_q_ref.copy()
            )
            references[side] = tcp_ref.copy()

        # One paired zero-motion MuJoCo validation covers both followers.
        self._check_clearance(fresh, {})

        if self._late(self.last_send):
            return

        verify_clutches("stream preparation after geometry validation")

        for peer in SIDES:
            self._check_feedback(peer, fresh[peer])

        # Recheck clutches and feedback before each backend begin.
        # No servo target is submitted during this preparation.
        for side in sides:
            verify_clutches("stream begin")

            for peer in SIDES:
                self._check_feedback(peer, fresh[peer])

            self.lifecycle.begin(side)
            self.startup_anchors[side] = anchors[side]

            st = self.state[side]
            st.target = references[side][:3].copy()
            st.previous = np.zeros(3)

    def _check_frame(self, frame):
        from dasl_rb5_sim.hardware.cb06_health import assess_leader_frame
        ok, reason = assess_leader_frame(frame)
        if not ok or np.asarray(frame.q).shape != (2, 7):
            raise RuntimeError(f"leader frame invalid: {reason}")
        age = self.clock() - frame.t_mono
        if not np.isfinite(age) or age < 0:
            raise RuntimeError("invalid leader frame timestamp")
        if age > MAX_AGE:
            raise StaleLeaderFrame(f"stale leader frame ({age*1000:.1f} ms)")
        pressed = {}
        for side in SIDES:
            raw = int(getattr(frame, "raw_" + side))
            pressed[side] = bool((raw >> 8) & 255)
            if pressed[side] != bool(getattr(frame, "clutch_" + side)):
                raise RuntimeError(f"{side}: inconsistent clutch data")
        return pressed

    def _release(self, side, obs):
        st = self.state[side]
        self.lifecycle.release(side)
        self.record_last_send.pop(side, None)
        self.startup_anchors.pop(side, None)
        self.last_send.pop(side, None)
        self.last_gap.pop(side, None)
        self.last_send_pair_age.pop(side, None)
        if not self.lifecycle.active:
            self.late_cycles = 0
        st.released = not (self.lifecycle.physical and side in self.lifecycle.stopping)
        st.hand = st.goal = None
        _, tcp_ref = reference_state(obs, required=self.lifecycle.physical)
        st.target = tcp_ref[:3].copy()
        st.previous = np.zeros(3)

    def _model(self, side):
        return self.models[side] if self._cycle_models is None else self._cycle_models[side]

    def _check_pose(self, side, obs, dq, *, recovery_hold=False):
        """Keep pose checks active during stopped recovery."""

        if recovery_hold and (
            not self.lifecycle.physical
            or np.any(dq)
            or self.lifecycle.active
            or not any(
                self.latches[s].latched
                for s in self.selected
            )
        ):
            raise RuntimeError(
                "recovery margin hold requires stopped latched streams"
            )

        hold_reason = None
        st, model = self.state[side], self._model(side)
        self._check_workspace(side, obs.tcp[:3], "reported TCP")
        for f in ((0.,) if not np.any(dq) else np.linspace(0., 1., 6)):
            q = obs.q + f * dq
            error = MotionInterrupted if f > 0 and self.lifecycle.physical else RuntimeError
            # Taeuk's existing joint/singularity margins apply in both modes.
            margins = self.watch.margins(q, model)
            reason = self.watch.stop_reason(margins)

            if reason:
                joint_margin, joint = margins[3], margins[4]

                other_reason = self.watch.stop_reason(
                    (*margins[:3], float("inf"), joint)
                )

                if (
                    recovery_hold
                    and other_reason is None
                    and 0. < joint_margin
                        < self.watch.s.joint_limit_stop_deg
                ):
                    hold_reason = (
                        f"J{joint} margin={joint_margin:.6f} deg "
                        f"< {self.watch.s.joint_limit_stop_deg:g} deg"
                    )
                else:
                    raise error(f"{side}: {reason}")

            p, _ = model.tcp(q)
            if np.max(np.abs(q - st.home_q)) > self.profile.joint_travel_deg + 1e-8:
                raise error(f"{side}: outside commissioning envelope (joint travel)")
            if (self.workspace_mode == "commissioning"
                    and np.linalg.norm(p + st.bias - st.home) > self.profile.travel_mm + 1e-8):
                raise error(f"{side}: outside commissioning envelope (Cartesian radius)")
            self._check_workspace(side, p + st.bias, "sampled FK TCP", proposed=f > 0)

        return hold_reason

    def _validated_increment(self, side, obs, target, dq_ref=None):
        # A planned increment starts at the controller reference; MuJoCo
        # must instead sweep from the measured joints to the predicted end.
        q_ref, tcp_ref = reference_state(obs, required=self.lifecycle.physical)
        target = vector(target, 3)
        self._check_workspace(side, target, "proposed TCP", proposed=True)
        self._check_workspace(side, tcp_ref[:3], "reference TCP")
        if (np.linalg.norm(target - tcp_ref[:3]) > self.profile.lead_mm + 1e-8
                or np.linalg.norm(target - obs.tcp[:3]) > self.profile.lead_mm + 1e-8):
            raise (MotionInterrupted if self.lifecycle.physical else RuntimeError)(f"{side}: excessive target lead")
        if dq_ref is None:
            # The target is frozen for this cycle. Recompute only its
            # prediction from the refreshed reference, without advancing
            # the mapper, acceleration state or target a second time.
            dq_ref = self._model(side).predict(q_ref, target - tcp_ref[:3], dyaw_deg=0.0)
        dq_ref = vector(dq_ref, 6)
        over = np.flatnonzero(
            np.abs(dq_ref) > self.limits.max_dq_deg + 1e-9
        )
        if over.size:
            details = ", ".join(
                f"J{j+1}: predicted={dq_ref[j]:+.6f} deg, "
                f"cap={self.limits.max_dq_deg[j]:.6f} deg"
                for j in over
            )

            raise (
                MotionInterrupted
                if self.lifecycle.physical
                else RuntimeError
            )(
                f"{side}: excessive reference joint increment "
                f"({details}); "
                f"reference lead="
                f"{np.linalg.norm(target-tcp_ref[:3]):.3f} mm; "
                f"tracking={obs.health.tracking_error_deg:.6f} deg"
            )
        measured_increment = q_ref + dq_ref - obs.q
        if obs.q_ref is not None:
            self._check_pose(side, replace(obs, q=q_ref, tcp=tcp_ref), dq_ref)
        self._check_pose(side, obs, measured_increment)
        return measured_increment

    def _refresh_dispatch(self, original, previous, refreshed, pending, moving,
                          *, increments_out=None):
        changed = False
        for side in SIDES:
            before, after = previous[side], refreshed[side]
            self._check_feedback(side, after)
            if side in self.startup_anchors:
                self._verify_startup(side, after, self.startup_anchors[side])
            self._check_workspace(side, after.tcp[:3], "refreshed TCP")
            q0, tcp0 = reference_state(before, required=True)
            q1, tcp1 = reference_state(after, required=True)
            self._check_workspace(side, tcp1[:3], "refreshed reference TCP")
            different = any(not np.array_equal(a, b) for a, b in (
                (before.q, after.q), (before.tcp, after.tcp),
                (q0, q1), (tcp0, tcp1),
            ))
            if after.received < before.received or (different and after.received == before.received):
                raise RuntimeError(f"{side}: measured joints changed without new telemetry")
            if side not in moving:
                original_q, _ = reference_state(original[side], required=True)
                if (np.max(np.abs(after.q - original[side].q)) > .05
                        or np.max(np.abs(q1 - original_q)) > .05):
                    raise RuntimeError(f"{side}: stationary joints changed during planning")
            changed |= different
        if changed:
            increments = {}
            for side in SIDES:
                obs = refreshed[side]
                if side in pending:
                    increments[side] = self._validated_increment(side, obs, pending[side])
                else:
                    self._check_pose(side, obs, np.zeros(6))
            # Include both proposals, even if one was already submitted in
            # this cycle. Never reuse a sweep seeded at the old measured pose.
            self._check_clearance(refreshed, increments)
            if increments_out is not None:
                increments_out.clear()
                increments_out.update(increments)
        return changed

    def _dispatch_pair(self, pending, validated, leader_frame):
        # All targets, RPYs and timestamps are frozen on the main thread.
        commands = {s: (pending[s].copy(), self.state[s].rpy.copy()) for s in SIDES}
        received = tuple(validated[s].received for s in SIDES)
        previous = {s: self.last_send[s] for s in SIDES}
        def submit(side, cancel):
            wall = time.perf_counter()
            def guard():
                now = self.clock()
                ages = [now-t for t in received]
                if (cancel.is_set() or not all(0 <= a <= MAX_AGE for a in ages)
                        or not 0 <= now-leader_frame.t_mono <= MAX_AGE
                        or any(now-t > self.max_gap_s for t in previous.values())):
                    raise RuntimeError("paired dispatch cancelled or timing/freshness expired")
                return now, max(ages)
            started, age = self.lifecycle.send(
                side, *commands[side], before=guard)
            return started, age, time.perf_counter()-wall
        results, errors = self.lifecycle.run_pair(submit, self.max_submission_s)
        for side, (started, age, duration) in results.items():
            self.last_gap[side] = started - previous[side]
            self.last_send[side] = started
            self.last_send_pair_age[side] = age
            self.commands += 1
            if duration > self.max_submission_s:
                errors.append(f"{side}: paired submission exceeded upstream limit")
        if errors:
            raise RuntimeError("paired dispatch failed: " + "; ".join(errors))

    def _late(self, sides):
        now = self.clock()
        return any(s in self.last_send and now - self.last_send[s] > self.max_gap_s for s in sides)

    def _count_late(self):
        self.late_cycles += 1
        if self.late_cycles >= self.max_late_cycles:
            raise RuntimeError(f"{self.late_cycles} consecutive late send-gap cycles")

    def _freeze_pending(self, pending, moving, observations, sent=()):
        # No new stream may start during late recovery. Freeze the unsent
        # active targets; preserve any target already submitted this cycle.
        # Validate the resulting pair together before another submission.
        if (not moving or not moving.issubset(pending)
                or not moving.issubset(self.last_send)):
            raise RuntimeError("send-gap exceeded without a validated active hold")
        self._count_late()
        held = {s: (pending[s] if s in sent else self.state[s].target).copy()
                for s in pending if s in moving}
        increments = {}
        for side in SIDES:
            obs = observations[side]
            if side in held:
                increments[side] = self._validated_increment(side, obs, held[side])
            else:
                self._check_pose(side, obs, np.zeros(6))
        self._check_clearance(observations, increments)
        self.last_proposed = {s: target.copy() for s,target in held.items()}
        return held

    def cycle(self, frame, observations, latest=None, *, enforce_deadline=True,
              latest_observations=None, cycle_started=None):
        from dasl_rb5_sim.control.dual_cycle import plan_candidate
        if self.lifecycle.fault:
            raise RuntimeError(f"latched fault: {self.lifecycle.fault}")
        started = self.clock() if cycle_started is None else cycle_started
        self.last_motion_profile = dict(
            plan_s=0., geom_s=0., geom_calls=0,
            geom_max_dq=0., refresh_s=0., guarded=0
        )
        self.last_proposed = {}
        self.last_pressed = None
        self.last_gate = "n/a"
        self.last_dispatch_mode = "serial"
        self.clearance_status = "NOT EVALUATED"
        self._geometry_cache.clear()
        try:
            self._cycle_models = {s: cycle_fk_model(self.models[s]) for s in SIDES}
            pressed = self._check_frame(frame)
            self.last_pressed = pressed.copy()
            check_selected_clutches(pressed, self.selected)
            new_frame = self.last_seq != frame.seq
            if self.last_seq is not None and frame.seq < self.last_seq:
                raise RuntimeError("leader sequence went backwards")
            self.last_seq = frame.seq
            if self.lifecycle.physical:
                if not enforce_deadline:
                    raise RuntimeError("physical deadline cannot be disabled")
                if latest is None or latest_observations is None:
                    raise RuntimeError("physical dispatch requires fresh clutch and telemetry reread")
                self.lifecycle.observe(observations)
            for side in SIDES:
                self._check_feedback(side, observations[side])
            if self.lifecycle.physical and self._wait_for_release(pressed, observations, latest):
                self.leader_watch.record_ok(0.)
                return
            for side in SIDES:
                if not pressed[side]:
                    self._release(side, observations[side])
            pending = {}
            increments = {}
            starting = []
            moving = set(self.lifecycle.active)
            if self.lifecycle.physical:
                moving = set(self.last_send)
                if self.lifecycle.active != moving.union(self.startup_anchors):
                    raise RuntimeError("stream state lacks startup anchor or successful submission")
                for side, anchor in self.startup_anchors.items():
                    self._verify_startup(side, observations[side], anchor)
            late = self.lifecycle.physical and self._late(moving)
            if late:
                self._count_late()
            for index, side in enumerate(SIDES):
                st, obs = self.state[side], observations[side]
                q_ref, tcp_ref = reference_state(obs, required=self.lifecycle.physical)
                # Idle measured state still has to be valid.
                if side not in moving:
                    self._check_pose(side, obs, np.zeros(6))
                if side not in self.selected:
                    continue  # Monitor peer state, but never map or plan it.
                angles = vector(frame.q[index], 7)
                raw = int(getattr(frame, "raw_" + side))
                if not pressed[side]:
                    if new_frame:
                        self.idle_filter(side, angles)
                    continue
                if self.lifecycle.physical and side in self.lifecycle.stopping:
                    st.released = False
                    continue
                if not st.released:
                    continue
                if new_frame:
                    if st.hand is None:
                        st.hand = self.hand_factory(side, tcp_ref[:3].copy())
                        st.hand.update(angles, raw & ~0xff00)
                        st.rpy = tcp_ref[3:].copy()
                    st.goal = vector(st.hand.update(angles, raw), 3)
                if st.hand is None or not st.hand.clutch.engaged:
                    if side in self.lifecycle.active:
                        raise RuntimeError(f"{side}: active stream lost clutch engagement")
                    continue
                if late:
                    if side in moving:
                        target = st.target.copy()
                        self.last_proposed[side] = target.copy()
                        pending[side] = target
                        increments[side] = self._validated_increment(side, obs, target)
                    continue
                if side not in self.lifecycle.active:
                    if np.linalg.norm(st.goal - tcp_ref[:3]) < 0.3:
                        continue
                    if self.lifecycle.physical:
                        starting.append(side)
                        continue
                    st.target = tcp_ref[:3].copy()
                    st.previous = np.zeros(3)
                plan_started = time.perf_counter()

                try:
                    if self.workspace_mode == "expanded":
                        candidate = bounded_expanded_candidate(
                            st.target, st.goal,
                            tcp_ref[:3], q_ref, self._model(side),
                            st.workspace, self.limits,
                            self.watch, st.previous,
                            self.profile.lead_mm,
                            EXPANDED_LOWER_MM,
                            EXPANDED_UPPER_MM
                        )
                    else:
                        candidate = plan_candidate(
                            st.target, st.goal,
                            tcp_ref[:3], q_ref, self._model(side),
                            st.workspace, self.limits,
                            self.watch, st.previous,
                            self.profile.lead_mm
                        )
                finally:
                    self.last_motion_profile["plan_s"] += (
                        time.perf_counter()-plan_started
                    )

                flags = getattr(
                    getattr(candidate, "plan", None),
                    "flags", {}
                )

                if flags.get("direct_guard", False):
                    self.last_motion_profile["guarded"] += 1
                if candidate.reason:
                    if self.lifecycle.physical and (
                        getattr(getattr(candidate, "plan", None), "stop", None) == candidate.reason
                        or candidate.reason in (
                            "Approved Cartesian lead exceeded",
                            "Approved joint lead exceeded",
                            "No bounded target on planned segment",
                            "Guarded target would exceed acceleration cap",
                            "Guarded target would exceed speed cap"
                        )
                    ):
                        raise MotionInterrupted(f"{side}: {candidate.reason}")
                    raise RuntimeError(f"{side}: {candidate.reason}")
                target, dq = vector(candidate.target, 3), vector(candidate.dq, 6)
                self.last_proposed[side] = target.copy()
                pending[side] = target
                increments[side] = self._validated_increment(side, obs, target, dq)
            if self.lifecycle.physical and not moving.issubset(pending):
                raise RuntimeError("active stream has no validated target")
            paired = (
                self.paired_dispatch and self.lifecycle.physical and not late
                and moving == set(SIDES) == set(pending)
                and not self.startup_anchors and not self.lifecycle.stopping
                and callable(getattr(self.clearance, "pair_separated", None))
            )
            if not paired:
                self._check_clearance(observations, increments)
            # Evaluate both proposals before recording either. Read the clutch
            # again to avoid dispatching after a release during planning.
            if latest is not None:
                current = self._check_frame(latest())
                self.last_pressed = current.copy()
                check_selected_clutches(current, self.selected)
                if current != pressed:
                    if self.lifecycle.physical:
                        raise MotionInterrupted("clutch changed; proposals discarded")
                    self.last_gate = "HOLD (clutch changed; proposals discarded)"
                    for side in SIDES:
                        if not current[side]:
                            self._release(side, observations[side])
                    return
            # The initial snapshot was fresh when planning started.
            # Physical proposals use the fresh paired feedback below.
            if not self.lifecycle.physical or not pending:
                for side in SIDES:
                    self._check_feedback(side, observations[side])
            if (not self.lifecycle.physical and enforce_deadline
                    and self.clock() - started > self.record_deadline_s):
                raise RuntimeError(
                    f"{self.record_deadline_s*1000:g} ms recording cycle deadline exceeded"
                )
            # Late holds must also use freshly validated feedback.
            validated = observations
            sent = set()
            if paired:
                # One final paired snapshot, before EITHER command.
                refreshed = latest_observations()
                self.lifecycle.observe(refreshed)
                started_refresh = time.perf_counter()
                try:
                    changed = self._refresh_dispatch(
                        observations, observations, refreshed, pending, moving,
                        increments_out=increments)
                    if not changed:
                        self._check_clearance(refreshed, increments)
                    # Extra conservative model check for independent progress.
                    separated = self.clearance.pair_separated(refreshed, increments)
                finally:
                    self.last_motion_profile["refresh_s"] += (
                        time.perf_counter()-started_refresh)
                validated = refreshed
                last_frame = latest()
                current = self._check_frame(last_frame)
                self.last_pressed = current.copy()
                check_selected_clutches(current, self.selected)
                if current != pressed:
                    raise MotionInterrupted("clutch changed before paired dispatch")
                for peer in SIDES:
                    self._check_feedback(peer, validated[peer])
                if separated and not self._late(moving):
                    self._dispatch_pair(pending, validated, last_frame)
                    self.last_dispatch_mode = "paired"
                    sent.update(pending)
                else:
                    self.last_dispatch_mode = "serial-fallback"
            for side in tuple(pending):
                if side not in pending or side in sent:
                    continue
                if not self.lifecycle.physical:
                    self.lifecycle.begin(side)
                if self.lifecycle.physical:
                    # Recheck freshness and clutch before EACH actual submission.
                    current = self._check_frame(latest())
                    self.last_pressed = current.copy()
                    check_selected_clutches(current, self.selected)
                    if current != pressed:
                        raise MotionInterrupted("clutch changed during physical dispatch")
                    refreshed = latest_observations()
                    self.lifecycle.observe(refreshed)
                    refresh_started = time.perf_counter()

                    try:
                        changed = self._refresh_dispatch(
                            observations, validated, refreshed,
                            pending, moving
                        )
                    finally:
                        self.last_motion_profile["refresh_s"] += (
                            time.perf_counter()-refresh_started
                        )
                    validated = refreshed
                    if changed:
                        current = self._check_frame(latest())
                        self.last_pressed = current.copy()
                        check_selected_clutches(current, self.selected)
                        if current != pressed:
                            raise MotionInterrupted("clutch changed during physical revalidation")
                    for peer in SIDES:
                        self._check_feedback(peer, validated[peer])
                    remaining = set(pending) - sent
                    if not late and self._late(remaining):
                        pending = self._freeze_pending(pending, moving, validated, sent)
                        late = True
                        current = self._check_frame(latest())
                        self.last_pressed = current.copy()
                        check_selected_clutches(current, self.selected)
                        if current != pressed:
                            raise MotionInterrupted("clutch changed during late hold validation")
                        for peer in SIDES:
                            self._check_feedback(peer, validated[peer])
                        if side not in pending:
                            continue  # Prepared arm waits for the next on-time cycle.
                target = pending[side]
                send_started = self.clock()
                if self.lifecycle.physical:
                    ages = {
                        p: send_started - validated[p].received
                        for p in SIDES
                    }
                    for peer, age in ages.items():
                        if not 0 <= age <= MAX_AGE:
                            raise RuntimeError(f"{peer}: stale controller telemetry")
                    if not late and self._late(set(pending)-sent):
                        raise MotionInterrupted("send-gap exceeded immediately before dispatch; proposals discarded")
                self.lifecycle.send(side, target, self.state[side].rpy)

                if self.record_timing_enabled:
                    now = self.clock()
                    last = self.record_last_send.get(side)
                    if last is not None:
                        gap = now - last
                        self.record_gap_count += 1
                        self.record_gap_max_s = max(self.record_gap_max_s, gap)
                        self.record_gap_misses += int(gap > self.record_deadline_s)
                    self.record_last_send[side] = now

                if self.lifecycle.physical:
                    self.last_send_pair_age[side] = max(ages.values())
                    previous_send = self.last_send.get(side)
                    if previous_send is not None:
                        self.last_gap[side] = send_started - previous_send
                    self.last_send[side] = send_started
                    self.startup_anchors.pop(side, None)
                moving.add(side)
                sent.add(side)
                self.commands += 1
                if self.lifecycle.physical and self.clock()-send_started > self.max_submission_s:
                    raise RuntimeError("physical submission exceeded configured send gap")
            if self.lifecycle.physical and not late:
                self.late_cycles = 0
            # Commit only after both records succeeded.
            for side, target in pending.items():
                st = self.state[side]
                st.previous = target - st.target
                st.target = target.copy()
            self.cycles += 1
            self.last_gate = ("SUBMITTED (joint limits and geometry checked)" if self.lifecycle.physical
                              else "ACCEPTED (geometry checked)" if self.clearance is not None
                              else "ACCEPTED (planner only)") if pending else "n/a"
            if late:
                self.last_gate = "HOLD (late send gap; unsent targets frozen and revalidated)"
            if self.lifecycle.physical and starting and not late:
                self._prepare_starting(starting, observations, pressed, latest, latest_observations)
                if not pending and self.startup_anchors:
                    self.last_gate = "HOLD (stream prepared; awaiting first validated proposal)"
            self.leader_watch.record_ok(0.)
        except StaleLeaderFrame as exc:
            if not self.lifecycle.physical:
                self.last_gate = f"REJECTED: {exc}"
                self.rejected_cycles += 1
                self.lifecycle.trip(exc)
                raise
            self.pause_stale_leader(exc, observations)
        except MotionInterrupted as exc:
            if not self.lifecycle.physical:
                self.last_gate = f"REJECTED: {exc}"
                self.rejected_cycles += 1
                self.lifecycle.trip(exc)
                raise
            self._interrupt(exc)
            self.leader_watch.record_ok(0.)
        except BaseException as exc:
            self.last_gate = f"REJECTED: {exc}"
            self.rejected_cycles += 1
            self.lifecycle.trip(exc)
            raise
        finally:
            self._cycle_models = None

    def close(self):
        if self.lifecycle.physical or self.lifecycle.active:
            self.lifecycle.trip("operator shutdown")
