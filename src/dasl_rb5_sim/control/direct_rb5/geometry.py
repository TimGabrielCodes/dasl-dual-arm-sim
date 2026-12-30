'Direct dual RB5 planning and stream lifecycle; no simulated scene.\n\nDefault transport is recording-only. Live planning defaults to the existing\nDASL rectangular workspace. Physical transmission additionally requires\nthe existing MuJoCo clearance checks and Taeuk joint limits.\nNo simulated follower control, viewer, physics stepping or controller\nconfiguration changes.\n'
from types import SimpleNamespace
import numpy as np
from dasl_rb5_sim.control.direct_rb5.common import SIDES, vector


class HeadlessClearance:
    """Use the installed DASL collision model and GeometryGate, not a simulation loop.

    Scene construction occurs once. Every check seeds both measured followers
    in controller coordinates, then uses the existing 0.05-degree sampling.
    This is an extra software check, not a safety-rated interlock or proof of
    separation during arbitrary asynchronous motion or stopping.
    """
    def __init__(self, rotations):
        import mujoco as mj
        from dasl_rb5_sim.scenes.aligned import make_scene
        from dasl_rb5_sim.scenes.dasl_workstation import DASLWorkstation
        from dasl_rb5_sim.safety.arm_monitor import ArmMonitor
        from dasl_rb5_sim.safety.collision import WorkstationMonitor
        from dasl_rb5_sim.safety.dual_envelope import GeometryGate
        from dasl_rb5_sim.hardware.joint_coordinates import cb06_to_simulation_radians
        rig = DASLWorkstation()
        for side in SIDES:
            if not np.allclose(rotations[side], rig.rotation(side), atol=1e-8):
                raise RuntimeError(f"{side}: mount configuration differs from clearance model")
        model, _, pairs = make_scene(rig=rig)
        # Same ordered names as the installed adapters/channel.py JOINTS.
        names = ("base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3")
        ids = {s: np.array([model.joint(f"{s}_{n}").id for n in names], dtype=int) for s in SIDES}
        addresses = {s: model.jnt_qposadr[ids[s]] for s in SIDES}
        if (len(np.unique(np.concatenate(list(addresses.values())))) != 12
                or not all(np.all(model.jnt_limited[ids[s]]) for s in SIDES)
                or not all(np.all(model.jnt_type[ids[s]] == mj.mjtJoint.mjJNT_HINGE) for s in SIDES)):
            raise RuntimeError("invalid follower collision-model joint mapping")
        # GeometryGate only needs this subset of the original scene and bridge.
        scene = SimpleNamespace(model=model, data=mj.MjData(model), pairs=pairs,
            arm_monitor=ArmMonitor(model, None),
            workstation_monitor=WorkstationMonitor(model, limit=.020))
        bridge = SimpleNamespace(joint_ids=ids, qpos_addresses=addresses)
        self.scene, self.bridge = scene, bridge
        self.gate = GeometryGate(scene, bridge)
        self.convert = cb06_to_simulation_radians

    def validate(self, observations, increments):
        for side in SIDES:
            q = self.convert(vector(observations[side].q, 6))
            jl = self.scene.model.jnt_range[self.bridge.joint_ids[side]]
            if np.any(q < jl[:, 0]) or np.any(q > jl[:, 1]):
                raise RuntimeError(f"{side}: measured joints outside collision model limits")
            self.scene.data.qpos[self.bridge.qpos_addresses[side]] = q
        moving = {s: vector(dq, 6) for s, dq in increments.items()}
        if not moving:
            self.gate.validate_pair({})
            return
        # Preserve per-arm swept checks and the simultaneous dual sweep.
        for side, dq in moving.items():
            self.gate.validate(side, dq)
        if len(moving) == 2:
            self.gate.validate_pair(moving)


    def pair_separated(self, observations, increments):
        """Conservative inter-arm bound over independent joint progress.

        Existing sampled sweeps must pass first. If this extra bound cannot
        establish separation in the model, use the established serial path.
        This is not a guarantee about the real controller's path or stopping.
        """
        import mujoco as mj
        model, trial = self.scene.model, self.gate.trial
        # The scene has exactly the same checked model, pairs and thresholds.
        trial.qpos[:] = self.scene.data.qpos
        for side in SIDES:
            trial.qpos[self.bridge.qpos_addresses[side]] = self.convert(
                vector(observations[side].q, 6))
        mj.mj_kinematics(model, trial)
        # A proximal-to-distal telescoping bound: prior proximal rotations
        # carry the downstream joint anchor and geometry together. Each
        # hinge moves a point by at most |angle| * distance from its anchor.
        joints = {}
        for side in SIDES:
            for jid, angle in zip(self.bridge.joint_ids[side],
                                  np.radians(vector(increments[side], 6))):
                body = int(model.jnt_bodyid[jid])
                if body in joints:
                    return False
                joints[body] = (int(jid), abs(float(angle)))
        movement = {}
        def bound(g):
            if g in movement:
                return movement[g]
            radius = float(model.geom_rbound[g])
            if (int(model.geom_type[g]) not in
                    (int(mj.mjtGeom.mjGEOM_BOX), int(mj.mjtGeom.mjGEOM_MESH))
                    or not np.isfinite(radius) or radius <= 0):
                return float("inf")
            body = int(model.geom_bodyid[g])
            distance = 0.
            while body:
                if body in joints:
                    jid, angle = joints[body]
                    distance += angle * (
                        np.linalg.norm(trial.geom_xpos[g] - trial.xanchor[jid])
                        + radius)
                body = int(model.body_parentid[body])
            movement[g] = distance
            return distance
        checked = False
        for a, b, limit, inclusive, label in self.gate.pairs:
            if label != "Inter-arm clearance":
                continue
            checked = True
            required = limit + bound(a) + bound(b) + .001
            if not np.isfinite(required) or required >= 10.:
                return False
            distance = mj.mj_geomDistance(model, trial, a, b, 10., None)
            if not np.isfinite(distance) or distance <= required:
                return False
        return checked
