"""Core simulation engine for Dasl-RB5-Sim.

Provides programmatic access to the dual RB-Y1 leader
and dual RB5 follower simulation environment.

No Gradio interface or graphical viewer is required.
No physical robot commands are issued.
"""

from __future__ import annotations


from copy import deepcopy

import mujoco as mj
import numpy as np

from dasl_rb5_sim.adapters.rb5_teleop import RB5TeleopAdapter

from dasl_rb5_sim.core.soft_limits import (
    MotionRejected,
    find_safe_step,
)


class Simulation:
    """Manage the DASL four-arm simulation environment."""

    def __init__(
        self,
        *,
        workstation=None,
        workstation_clearance=0.020,
        planner_factory=None,
        kinematics_factory=None,
        collision_monitor=None,
    ) -> None:
        # Select the requested simulation environment.
        self.workstation = workstation
        self.planner_factory = planner_factory

        # Reuse the existing aligned four-arm scene.
        from ..scenes import aligned
        self.scene = aligned

        # Use the existing DASL teleoperation implementation.
        if workstation is None:
            self.backend = RB5TeleopAdapter()
        else:
            from dasl_rb5_sim.adapters.workstation import (
                WorkstationAdapter,
            )

            self.backend = WorkstationAdapter(workstation)

        # Read the configured control period.
        self.backend.kinematics_factory = kinematics_factory
        self.dt = self.backend.period

        # Create the MuJoCo environment.
        self.model, self.chains, self.pairs = (
            self.scene.make_scene(rig=self.workstation)
        )

        # Optional workstation collision monitoring.
        self.workstation_monitor = None
        from ..safety.arm_monitor import ArmMonitor

        self.arm_monitor = ArmMonitor(
            self.model,
            collision_monitor,
        )


        if workstation is not None:
            from dasl_rb5_sim.safety.collision import (
                WorkstationMonitor,
            )

            self.workstation_monitor = WorkstationMonitor(
                self.model,
                limit=workstation_clearance,
            )

        # Preserve the validated starting leader configuration.
        # Angles are expressed in degrees at this boundary.
        self.home = np.array(
            [
                [0, 35, 0, -45, 0, 0, 0],
                [0, -35, 0, -45, 0, 0, 0],
            ],
            dtype=float,
        )

        # Initialize both independent control channels.
        self.episode = 0
        # Opt-in simulation-only partial motion.
        self.partial_motion = False
        self.reset()

    def _attach_planners(self, arms):
        """Initialize independent Cartesian planners."""

        if self.planner_factory is None:
            return

        for arm in arms:

            arm.planner = self.planner_factory(arm.side)

            if not callable(
                getattr(arm.planner, "plan", None)
            ):
                raise TypeError(
                    "Expected a planner with plan(state)"
                )

        if arms[0].planner is arms[1].planner:
            raise ValueError(
                "Return a fresh planner for each arm"
            )

    def reset(self) -> None:
        """Restore both leaders and followers to their initial poses."""

        # Use fresh data to avoid retaining previous simulation state.
        data = mj.MjData(self.model)

        arms = self.backend.create_channels(
            self.model,
            self.chains,
            self.scene.SIDES,
        )

        # Preserve the original clutch initialization sequence.
        # Release once, then engage twice.
        for pressed in (False, True, True):
            for arm, angles in zip(arms, self.home):
                arm.update(
                    self.model,
                    data,
                    np.deg2rad(angles),
                    pressed,
                )

        # Calculate body and endpoint positions.
        mj.mj_forward(self.model, data)
        if self.backend.kinematics_factory is not None:
            for arm in arms:
                arm.verify(data)

        # Validate the initial joint configuration.
        positions = data.qpos[self.model.jnt_qposadr]
        limits = self.model.jnt_range
        limited = self.model.jnt_limited.astype(bool)

        outside = (
            (positions < limits[:, 0])
            | (positions > limits[:, 1])
        )

        if not np.isfinite(positions).all():
            raise ValueError("Non-finite initial joint positions.")

        if np.any(outside & limited):
            raise ValueError("Initial pose exceeds joint limits.")

        # Preserve the existing monitored clearance threshold.
        distances = np.array(
            [
                mj.mj_geomDistance(
                    self.model, data, a, b, 10.0, None
                )
                for a, b in self.pairs
            ]
        )

        if (
            distances.size == 0
            or not np.isfinite(distances).all()
            or distances.min() < 0.05
        ):
            raise ValueError("Invalid initial RB5 clearance.")

        # Check the workstation before publishing the reset pose.
        if self.workstation_monitor is not None:
            reason = self.workstation_monitor.violation(data)

            if reason is not None:
                raise ValueError(reason)

        reason = self.arm_monitor.violation(data)

        if reason is not None:
            raise ValueError(reason)

        # Publish the pose only after validation succeeds.
        if self.workstation is None:
            for arm in arms:
                arm.mount = np.array([self.scene.FLAT_X[arm.side], 0.0, 0.0])

        self.episode += 1
        self._attach_planners(arms)
        self.data = data
        self.arms = arms

        self.current = self.home.copy()
        self.target = self.home.copy()
        self.enabled = [True, True]

    def observe(self) -> dict:
        """Return an independent snapshot of the robot positions.

        Units:
            Joint positions: radians
            Endpoint positions: meters in the world frame
            Time: seconds

        Arm order:
            Row 0: left
            Row 1: right
        """

        leaders = []
        followers = []
        endpoints = []

        for arm in self.arms:
            leader_ids = self.model.jnt_qposadr[arm.leader]
            follower_ids = self.model.jnt_qposadr[arm.follower]

            leaders.append(
                self.data.qpos[leader_ids].copy()
            )

            followers.append(
                self.data.qpos[follower_ids].copy()
            )

            endpoints.append(
                self.data.site(
                    arm.side + "_tip"
                ).xpos.copy()
            )

        return {
            "time": float(self.data.time),
            "dt": float(self.dt),
            "leader_positions": np.array(leaders),
            "follower_positions": np.array(followers),
            "follower_endpoints": np.array(endpoints),
        }


    def recover(self, leader_targets, clutches=None):
        """Retry one corrected command from the accepted pose.

        Existing controller state is preserved if the
        recovery candidate fails validation.
        """

        if clutches is None:
            clutches = tuple(self.enabled)

        return self.step(
            leader_targets,
            clutches=clutches,
            reanchor=True,
        )


    def _evaluate_candidate(
        self,
        candidate_current,
        clutches,
        *,
        reanchor=False,
    ):
        """Evaluate a candidate without committing simulation state.

        Returns:
            candidate_arms, trial, clearance, reason

        A rejected candidate must not modify the accepted
        controller or MuJoCo state.
        """

        # Construct isolated controller channels.
        if reanchor:
            candidate_arms = self.backend.recovery_channels(
                self.model,
                self.chains,
                self.arms,
                self.observe()["leader_positions"],
                self.enabled,
            )
            self._attach_planners(candidate_arms)
        else:
            candidate_arms = deepcopy(self.arms)

        # Construct isolated MuJoCo data.
        trial = mj.MjData(self.model)
        trial.qpos[:] = self.data.qpos
        trial.time = self.data.time + self.dt

        # Apply the candidate leader motion.
        for k, arm in enumerate(candidate_arms):
            arm.update(
                self.model,
                trial,
                np.deg2rad(candidate_current[k]),
                bool(clutches[k]),
            )

        # Validate all model joint positions.
        positions = trial.qpos[self.model.jnt_qposadr]
        limits = self.model.jnt_range

        if not np.isfinite(positions).all():
            raise RuntimeError(
                "Non-finite candidate joint positions."
            )

        outside = (
            (positions < limits[:, 0])
            | (positions > limits[:, 1])
        )

        invalid = np.flatnonzero(
            outside & self.model.jnt_limited.astype(bool)
        )

        if invalid.size:
            joint_id = int(invalid[0])
            name = self.model.joint(joint_id).name

            angle = np.degrees(positions[joint_id])
            lower, upper = np.degrees(limits[joint_id])

            reason = (
                f"{name}: requested {angle:.3f} deg, "
                f"allowed {lower:.3f} to {upper:.3f} deg"
            )

            return None, None, None, reason

        # Update body and geometry positions.
        mj.mj_forward(self.model, trial)

        # Preserve optional kinematics verification.
        if self.backend.kinematics_factory is not None:
            for arm in candidate_arms:
                arm.verify(trial)

        # Validate inter-arm clearance.
        distances = np.array([
            mj.mj_geomDistance(
                self.model,
                trial,
                a,
                b,
                10.0,
                None,
            )
            for a, b in self.pairs
        ])

        if (
            distances.size == 0
            or not np.isfinite(distances).all()
        ):
            raise RuntimeError(
                "Invalid clearance measurement."
            )

        clearance = float(distances.min())

        # Preserve the existing 50 mm requirement.
        if clearance < 0.05:
            reason = (
                f"Candidate clearance "
                f"{clearance * 1000:.2f} mm "
                "is below 50 mm"
            )

            return None, None, clearance, reason

        # Preserve workstation collision monitoring.
        if self.workstation_monitor is not None:
            reason = self.workstation_monitor.violation(
                trial
            )

            if reason is not None:
                return None, None, clearance, reason

        # Preserve RB5 self-collision monitoring and
        # optional custom collision rules.
        reason = self.arm_monitor.violation(trial)

        if reason is not None:
            return None, None, clearance, reason

        # Return an isolated, validated candidate.
        return candidate_arms, trial, clearance, None


    def _find_partial_candidate(
        self,
        candidate_current,
        clutches,
        *,
        reanchor=False,
    ):
        """Search for a validated fraction of the requested motion.

        Evaluations use isolated controller and MuJoCo states.
        Zero progress is treated as a hold, never a commit.
        """
        start = self.current.copy()
        delta = candidate_current - start

        def evaluate(fraction):
            proposed = start + fraction * delta

            arms, trial, clearance, reason = (
                self._evaluate_candidate(
                    proposed,
                    clutches,
                    reanchor=reanchor,
                )
            )

            if reason is not None:
                raise MotionRejected(reason)

            return proposed, arms, trial, clearance

        result = find_safe_step(evaluate)

        if result.fraction == 0.0:
            return None, result.warning

        proposed, arms, trial, clearance = result.candidate

        return (
            (
                proposed,
                arms,
                trial,
                clearance,
                result.fraction,
            ),
            result.warning,
        )


    def step(
        self,
        leader_targets,
        clutches=(True, True),
        *, reanchor=False,
    ) -> dict:
        """Advance one kinematic control interval.

        Parameters
        ----------
        leader_targets:
            Desired leader angles in radians, shape (2, 7).
            Row zero is left and row one is right.

        clutches:
            Independent left and right clutch states.

        Returns
        -------
        A dictionary containing acceptance status,
        observations and rejection information.
        """

        targets = np.asarray(leader_targets, dtype=float)

        if targets.shape != (2, 7):
            raise ValueError("Expected leader targets shaped (2, 7).")

        if not np.isfinite(targets).all():
            raise ValueError("Leader targets must be finite.")

        if len(clutches) != 2 or not all(
            isinstance(value, (bool, np.bool_))
            for value in clutches
        ):
            raise ValueError("Expected two Boolean clutch states.")

        # Validate requested leader positions before motion.
        for k, arm in enumerate(self.arms):
            ids = np.asarray(arm.leader, dtype=int)
            limits = self.model.jnt_range[ids]
            limited = self.model.jnt_limited[ids].astype(bool)

            outside = (
                (targets[k] < limits[:, 0])
                | (targets[k] > limits[:, 1])
            )

            invalid = np.flatnonzero(outside & limited)

            if invalid.size:
                j = int(invalid[0])
                name = self.model.joint(int(ids[j])).name

                return {
                    "accepted": False,
                    "reason": f"Leader joint limit exceeded: {name}",
                    "observation": self.observe(),
                    "minimum_clearance": None,
                }

        # Existing control channels use degrees internally.
        target_deg = np.degrees(targets)

        # Preserve the existing 20-degree-per-second rate limit.
        max_step = 20.0 * self.dt

        candidate_current = self.current + np.clip(
            target_deg - self.current,
            -max_step,
            max_step,
        )



        candidate_arms, trial, clearance, reason = (
            self._evaluate_candidate(
                candidate_current,
                clutches,
                reanchor=reanchor,
            )
        )

        fraction = 1.0
        warning = None

        # Attempt a smaller validated motion only when enabled.
        if reason is not None and self.partial_motion:
            partial, warning = self._find_partial_candidate(
                candidate_current,
                clutches,
                reanchor=reanchor,
            )

            if partial is not None:
                (
                    candidate_current,
                    candidate_arms,
                    trial,
                    clearance,
                    fraction,
                ) = partial

        # No safe candidate was found.
        if candidate_arms is None:
            return {
                "accepted": False,
                "reason": reason,
                "observation": self.observe(),
                "minimum_clearance": clearance,
                "motion_fraction": 0.0,
                "limited": False,
            }

        # Commit only the validated candidate.
        self.arms = candidate_arms
        self.data = trial
        self.current = candidate_current
        self.target = target_deg.copy()
        self.enabled = list(clutches)

        return {
            "accepted": True,
            "reason": None,
            "observation": self.observe(),
            "minimum_clearance": clearance,
            "motion_fraction": fraction,
            "limited": fraction < 1.0,
            "limit_reason": (
                warning if fraction < 1.0 else None
            ),
        }
