"""Shared dual-arm envelope and collision checks.

Used by the physical dual script (examples/dual_cb06_cartesian_async.py)
and by the simulation validation harness, so both run the same checks.
GeometryGate and ApprovedRange are moved unchanged from that script.

Nothing here transmits commands.
"""

from __future__ import annotations

import mujoco as mj
import numpy as np

from dasl_rb5_sim._teleop.kinematics import D4, D6
from dasl_rb5_sim._teleop.safety import joint_limit_margin, singular_distance
from .rectangular_workspace import RECT_HALF_MM, RectangularRange
from dasl_rb5_sim.hardware.joint_coordinates import cb06_to_simulation_radians


def _shoulder_from_flange(t):
    """Same arithmetic as RB5Model.shoulder_margin, from an already computed flange transform."""
    p05 = t[:3, 3] + D6 * t[:3, 1]
    return np.hypot(p05[0], p05[1]) - D4


class GeometryGate:
    """Sampled collision validation for one moving follower."""

    def __init__(self, sim, bridge):
        self.sim = sim
        self.model = sim.model
        self.trial = mj.MjData(self.model)

        self.addresses = bridge.qpos_addresses
        self.joint_ids = bridge.joint_ids

        mon = sim.arm_monitor
        wm = sim.workstation_monitor

        if mon.extra is not None:
            raise ValueError(
                "Custom collision rules require the original monitor"
            )

        if not sim.pairs or wm is None:
            raise ValueError("Missing collision monitors")

        # Preserve all existing collision pairs and thresholds.
        self.pairs = [
            (int(a), int(b), 0.050, False, "Inter-arm clearance")
            for a, b in sim.pairs
        ]

        self.pairs += [
            (int(a), int(b), wm.limit, False, "Workstation clearance")
            for a, b, _, _ in wm.pairs
        ]

        self.pairs += [
            (mon.ids[a], mon.ids[b], 0., True, "RB5 self-contact")
            for a, b in mon.pairs
        ]

        # Identify geometries affected by each follower's joints.
        # All pairs are checked at the initial configuration.
        # Only potentially moving pairs need repeated checks.
        self.moving = {}

        for side in self.addresses:
            bodies = set(
                self.model.jnt_bodyid[self.joint_ids[side]]
            )

            def moving(geom):
                body = int(self.model.geom_bodyid[geom])

                while body:
                    if body in bodies:
                        return True

                    body = int(self.model.body_parentid[body])

                return False

            self.moving[side] = [
                pair for pair in self.pairs
                if moving(pair[0]) or moving(pair[1])
            ]

        # Precompute conservative bounding spheres.
        self.bounds = {}
        radii = self.model.geom_rbound

        known = np.isin(
            self.model.geom_type,
            [mj.mjtGeom.mjGEOM_BOX, mj.mjtGeom.mjGEOM_MESH]
        ) & np.isfinite(radii) & (radii > 0)

        for key, pairs in [(None, self.pairs), *self.moving.items()]:
            a = np.array([p[0] for p in pairs], dtype=int)
            b = np.array([p[1] for p in pairs], dtype=int)
            limits = np.array([p[2] for p in pairs])

            radius = radii[a] + radii[b] + limits + 0.001

            self.bounds[key] = (
                a, b, radius ** 2,
                known[a] & known[b]
            )

    def validate(self, side, dq_deg):
        q0 = self.sim.data.qpos.copy()
        addr = self.addresses[side]

        dq = np.asarray(dq_deg, dtype=float)

        if dq.shape != (6,) or not np.isfinite(dq).all():
            raise RuntimeError("Invalid joint movement")

        delta = np.radians(dq)
        target = q0[addr] + delta

        lo, hi = self.model.jnt_range[
            self.joint_ids[side]
        ].T

        if np.any(target < lo) or np.any(target > hi):
            raise RuntimeError(
                "Predicted joint outside display limits"
            )

        # Preserve the existing 0.05-degree sampling resolution.
        count = max(
            1,
            int(np.ceil(np.max(np.abs(dq)) / 0.05))
        )

        for i in range(count + 1):
            self.trial.qpos[:] = q0
            self.trial.qpos[addr] += delta * (i / count)

            # Geometry positions only. No dynamics calculation
            # is needed for these distance queries.
            mj.mj_kinematics(self.model, self.trial)

            pairs = (
                self.pairs if i == 0
                else self.moving[side]
            )

            key = None if i == 0 else side
            a_ids, b_ids, threshold, bounded = self.bounds[key]

            displacement = (
                self.trial.geom_xpos[a_ids]
                - self.trial.geom_xpos[b_ids]
            )

            separation = np.einsum(
                "ij,ij->i", displacement, displacement
            )

            if not np.isfinite(separation).all():
                raise RuntimeError("Invalid geometry positions")

            candidates = np.flatnonzero(
                ~bounded | (separation <= threshold)
            )

            for idx in candidates:
                a, b, limit, inclusive, label = pairs[idx]
                distance = mj.mj_geomDistance(
                    self.model,
                    self.trial,
                    a,
                    b,
                    10.,
                    None,
                )

                if (
                    not np.isfinite(distance)
                    or distance < limit
                    or (inclusive and distance == limit)
                ):
                    raise RuntimeError(
                        f"{label}: {distance * 1000:.3f} mm"
                    )




    def validate_pair(self, dq_by_side):
        """Sampled collision check with BOTH followers moving together.

        dq_by_side: {"left": dq6, "right": dq6}; an arm absent from the dict stays still.
        Uses the same sampling resolution (0.05 deg), joint limits and clearance thresholds as
        validate(). Every pair is checked at every sample, so inter-arm clearance is covered
        while the arms move at the same time. Raises RuntimeError on the first violation.
        """
        q0 = self.sim.data.qpos.copy()
        deltas = {}
        for side in self.addresses:
            dq = np.asarray(dq_by_side.get(side, np.zeros(6)), dtype=float)
            if dq.shape != (6,) or not np.isfinite(dq).all():
                raise RuntimeError("Invalid joint movement")
            target = q0[self.addresses[side]] + np.radians(dq)
            lo, hi = self.model.jnt_range[self.joint_ids[side]].T
            if np.any(target < lo) or np.any(target > hi):
                raise RuntimeError("Predicted joint outside display limits")
            deltas[side] = np.radians(dq)

        largest = max(float(np.max(np.abs(np.degrees(d)))) for d in deltas.values())
        count = max(1, int(np.ceil(largest / 0.05)))

        a_ids, b_ids, threshold, bounded = self.bounds[None]
        for i in range(count + 1):
            self.trial.qpos[:] = q0
            for side, delta in deltas.items():
                self.trial.qpos[self.addresses[side]] += delta * (i / count)
            mj.mj_kinematics(self.model, self.trial)

            displacement = self.trial.geom_xpos[a_ids] - self.trial.geom_xpos[b_ids]
            separation = np.einsum("ij,ij->i", displacement, displacement)
            if not np.isfinite(separation).all():
                raise RuntimeError("Invalid geometry positions")

            for idx in np.flatnonzero(~bounded | (separation <= threshold)):
                a, b, limit, inclusive, label = self.pairs[idx]
                distance = mj.mj_geomDistance(self.model, self.trial, a, b, 10., None)
                if (
                    not np.isfinite(distance)
                    or distance < limit
                    or (inclusive and distance == limit)
                ):
                    raise RuntimeError(f"{label} (joint motion, both arms): {distance * 1000:.3f} mm")


class ApprovedRange:
    def __init__(self, origin, radius):
        self.origin = np.asarray(origin, dtype=float).copy()
        self.radius = float(radius)

    def clamp(self, p):
        p = np.asarray(p, dtype=float)
        d = p - self.origin
        n = np.linalg.norm(d)

        if n <= self.radius:
            return p.copy()

        return self.origin + d * (self.radius / n)




class LeaderGate:
    """Keep invalid poses out of the viewer and discard the old clutch anchor."""

    def __init__(self, model, ids, side="left"):
        self.side = side
        self.bounds = model.jnt_range[ids]
        self.limited = model.jnt_limited[ids].astype(bool)
        self.names = [model.joint(int(i)).name for i in ids]
        self.wait_release = True

    def check(self, angles, raw):
        if angles.shape != (7,) or not np.isfinite(angles).all():
            raise ValueError("Invalid leader measurement")
        if ((raw >> 8) & 255) not in (0, 1):
            raise ValueError("Invalid clutch byte")
        lo, hi = self.bounds.T
        bad = np.flatnonzero(self.limited & ((angles < lo) | (angles > hi)))
        if bad.size:
            self.wait_release = True
            return (
                " | ".join(
                    f"{self.names[j]} {np.degrees(angles[j]):+.2f} deg "
                    f"(allowed {np.degrees(lo[j]):+.2f} to {np.degrees(hi[j]):+.2f})"
                    for j in bad
                )
                + f" | Release {self.side} clutch and return inside limits"
            )
        if self.wait_release and raw & 256:
            return f"In range | Release {self.side} clutch before re-engaging"
        self.wait_release = False
        return None




SIDES = ("left", "right")


class DualEnvelope:
    """State and candidate checks for both followers.

    Inputs are joint angles in degrees (CB06 convention) per side.
    Outputs are reason strings, or None when a check passed.
    Nothing is raised to the caller except through the returned reasons.
    """

    def __init__(
        self,
        sim,
        bridge,
        models,
        biases,
        watch,
        home_deg,
        home_tcp_mm,
        travel_mm,
        joint_travel_deg,
    ):
        self.sim = sim
        self.bridge = bridge
        self.models = models
        self.biases = biases
        self.watch = watch
        self.home_deg = {s: np.asarray(home_deg[s], dtype=float).copy() for s in SIDES}
        self.home_tcp = {s: np.asarray(home_tcp_mm[s], dtype=float).copy() for s in SIDES}
        self.travel_mm = float(travel_mm)
        self.joint_travel_deg = float(joint_travel_deg)
        self.gate = GeometryGate(sim, bridge)
        # Stop reason of each side at the last measured state, keyed by its exact joint bytes.
        # Used only for fraction 0 of a candidate, whose joints are then identical.
        self._stop_cache = {}

    def fk(self, side, q_deg):
        return self.models[side].tcp(q_deg)[0] + self.biases[side]

    def _stop(self, side, q_deg):
        return self.watch.stop_reason(self.watch.margins(q_deg, self.models[side]))

    def _display_reason(self, side, q_deg):
        limits = self.sim.model.jnt_range[self.bridge.joint_ids[side]]
        v = cb06_to_simulation_radians(q_deg)
        if np.any(v < limits[:, 0]) or np.any(v > limits[:, 1]):
            return "display limit"
        return None

    def set_state(self, q_deg):
        """Write measured joints into the simulated followers.

        Returns {side: reason or None} for display limits and stop margins.
        """
        q = {s: np.asarray(q_deg[s], dtype=float) for s in SIDES}
        for s in SIDES:
            self.sim.data.qpos[self.bridge.qpos_addresses[s]] = cb06_to_simulation_radians(q[s])
        mj.mj_forward(self.sim.model, self.sim.data)

        reasons = {}
        self._stop_cache = {}
        for s in SIDES:
            if not np.isfinite(q[s]).all():
                reasons[s] = "non-finite joints"
                continue
            display = self._display_reason(s, q[s])
            if display:
                reasons[s] = display
                continue
            stop = self._stop(s, q[s])
            reasons[s] = stop
            self._stop_cache[s] = (q[s].tobytes(), stop)
        return reasons

    def state_clearance(self, q_deg):
        """Inter-arm and workstation clearance at the measured state, both arms at rest."""
        self.set_state(q_deg)
        for s in SIDES:
            try:
                self.gate.validate(s, np.zeros(6))
            except RuntimeError as exc:
                return str(exc)
        return None

    def candidate(self, q_deg, side, dq_deg):
        """Check one proposed joint increment for `side` from the measured state.

        Returns a dict with keys: measured_stop, predicted_stop, envelope, clearance.
        The predicted check is the same sampled line the physical script uses.

        One flange transform is computed per predicted fraction and shared by the shoulder margin
        and the TCP (same arithmetic as RB5Model). Fraction 0 reuses the stop reason from
        set_state only when its joints are byte-identical to the measured joints.
        """
        q = {s: np.asarray(q_deg[s], dtype=float) for s in SIDES}
        return self._checked_step(q, side, dq_deg, self.set_state(q))

    def candidates(self, q_deg, increments):
        """Supervisor only. Both steps share one measured pose and one MuJoCo refresh.

        GeometryGate samples on trial data. Never carry a measured verdict across cycles.
        The caller must still perform validate_pair for simultaneous motion.
        """
        q = {s: np.asarray(q_deg[s], dtype=float).copy() for s in SIDES}
        measured = self.set_state(q)
        return {s: self._checked_step(q, s, dq, measured) for s, dq in increments.items()}

    def _cartesian_reason(self, side, fk):
        if np.linalg.norm(fk - self.home_tcp[side]) > self.travel_mm:
            return "outside approved motion envelope"

    def _checked_step(self, q, side, dq_deg, measured):
        result = {"measured_stop": None, "predicted_stop": None, "envelope": None, "clearance": None}

        found = [f"{s}: {r}" for s, r in measured.items() if r]
        result["measured_stop"] = "; ".join(found) or None

        dq = np.asarray(dq_deg, dtype=float)
        if dq.shape != (6,) or not np.isfinite(dq).all():
            result["predicted_stop"] = "non-finite joint increment"
            return result

        model = self.models[side]
        bias = self.biases[side]
        cached = self._stop_cache.get(side)
        stop_reason = None
        travel_reason = None

        for fraction in np.linspace(0.0, 1.0, 6):
            candidate = q[side] + fraction * dq
            t = model.flange(candidate)

            if stop_reason is None:
                if cached is not None and cached[0] == candidate.tobytes():
                    reason = cached[1]
                else:
                    jl, joint = joint_limit_margin(candidate, self.watch.s.joint_limit_deg)
                    margins = (singular_distance(candidate[4]), _shoulder_from_flange(t),
                               singular_distance(candidate[2]), jl, joint)
                    reason = self.watch.stop_reason(margins)
                if reason:
                    stop_reason = reason

            if travel_reason is None:
                tcp = t[:3, 3] + t[:3, :3] @ model.offset
                fk = tcp + bias
                travel_reason = self._cartesian_reason(side, fk)
                if travel_reason is None and np.max(np.abs(candidate - self.home_deg[side])) > self.joint_travel_deg:
                    travel_reason = "outside approved motion envelope"

        result["predicted_stop"] = stop_reason
        result["envelope"] = travel_reason

        end = q[side] + dq
        if result["predicted_stop"] is None and self._display_reason(side, end):
            result["predicted_stop"] = "predicted joint outside display limits"

        try:
            self.gate.validate(side, dq)
        except RuntimeError as exc:
            result["clearance"] = str(exc)

        return result


class RectangularEnvelope(DualEnvelope):
    """Use the world-axis box at every sampled FK pose without changing shared limits."""

    def __init__(self, *args, rotations, half_mm=RECT_HALF_MM, boundary_tol_mm=0., **kwargs):
        super().__init__(*args, **kwargs)
        self.rect = {s: RectangularRange(self.home_tcp[s], rotations[s], half_mm) for s in SIDES}
        self.boundary_tol_mm = float(boundary_tol_mm)

    def _cartesian_reason(self, side, fk):
        if not np.isfinite(fk).all():
            return "non-finite rectangular workspace position"
        reasons = self.rect[side].violations(fk, tol_mm=self.boundary_tol_mm)
        return reasons[0] if reasons else None
