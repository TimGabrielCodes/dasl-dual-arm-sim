"""Optional native collision sweeps for MuJoCo 4.2.0."""

import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import mujoco
import numpy as np

from .dual_envelope import GeometryGate

VERSION = "4.2.0"
SOURCE = Path(__file__).with_suffix(".cpp")


def _paths():

    if mujoco.__version__ != VERSION:
        raise RuntimeError(
            f"Native geometry requires MuJoCo {VERSION}"
        )

    package = Path(mujoco.__file__).resolve().parent

    key = hashlib.sha256(
        SOURCE.read_bytes()
        + str(package).encode()
        + VERSION.encode()
    ).hexdigest()[:16]

    cache = Path(
        os.environ.get(
            "XDG_CACHE_HOME",
            Path.home() / ".cache"
        )
    )

    target = cache / "dasl-rb5" / f"native-geometry-{key}.so"

    return package, target


def build_native_geometry():

    package, target = _paths()

    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:

        out = Path(tmp) / "geometry.so"

        subprocess.run([
            "g++", "-O3", "-std=c++17",
            "-fno-fast-math", "-ffp-contract=off",
            "-shared", "-fPIC",
            f"-I{package / 'include'}",
            str(SOURCE),
            str(package / f"libmujoco.so.{VERSION}"),
            f"-Wl,-rpath,{package}",
            "-o", str(out)
        ], check=True)

        os.replace(out, target)

    return target


class PairGroup(ct.Structure):

    _fields_ = [("n", ct.c_int)] + [
        (name, ct.c_void_p)
        for name in (
            "a", "b", "limit", "inclusive",
            "threshold", "bounded"
        )
    ]


class NativeGeometryGate(GeometryGate):

    """Retain existing collision rules and sampling resolution."""

    def __init__(self, sim, bridge):

        super().__init__(sim, bridge)

        _, target = _paths()

        if not target.is_file():
            raise RuntimeError(
                "Native engine not built; run python -m "
                "dasl_rb5_sim.safety.native_geometry"
            )

        self.lib = ct.CDLL(str(target))

        self.lib.kernel_version.restype = ct.c_int

        if self.lib.kernel_version() != mujoco.mj_version():
            raise RuntimeError("Native MuJoCo ABI/version mismatch")

        self.lib.native_sweep.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            np.ctypeslib.ndpointer(
                dtype=np.float64,
                flags="C_CONTIGUOUS"
            ),
            ct.POINTER(PairGroup),
            ct.POINTER(PairGroup),
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_double)
        ]

        self.lib.native_sweep.restype = ct.c_int

        self._groups = {}
        self._storage = []

        for key, pairs in [
            (None, self.pairs), *self.moving.items()
        ]:

            a, b, threshold, bounded = self.bounds[key]

            arrays = tuple(
                np.ascontiguousarray(v, dtype=dt)
                for v, dt in zip(
                    (
                        a, b,
                        [p[2] for p in pairs],
                        [p[3] for p in pairs],
                        threshold, bounded
                    ),
                    (
                        np.int32, np.int32,
                        np.float64, np.uint8,
                        np.float64, np.uint8
                    )
                )
            )

            self._storage.extend(arrays)

            self._groups[key] = PairGroup(
                len(pairs),
                *(v.ctypes.data for v in arrays)
            )

    def _run(self, poses, key, paired):

        i, j, v = ct.c_int(), ct.c_int(), ct.c_double()

        code = self.lib.native_sweep(
            self.model._address,
            self.trial._address,
            len(poses),
            poses,
            ct.byref(self._groups[None]),
            ct.byref(self._groups[key]),
            ct.byref(i),
            ct.byref(j),
            ct.byref(v)
        )

        if code == 0:
            return

        if code == 2:
            raise RuntimeError("Invalid geometry positions")

        if code != 1:
            raise RuntimeError("Unknown native sweep result")

        pairs = (
            self.pairs if i.value == 0 or key is None
            else self.moving[key]
        )

        if not (
            0 <= i.value < len(poses)
            and 0 <= j.value < len(pairs)
        ):
            raise RuntimeError("Invalid native failure index")

        label = pairs[j.value][4]

        if paired:
            label += " (joint motion, both arms)"

        raise RuntimeError(
            f"{label}: {v.value*1000:.3f} mm"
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

        count = max(
            1, int(np.ceil(np.max(np.abs(dq)) / .05))
        )

        poses = np.tile(q0, (count+1, 1))

        poses[:, addr] += (
            delta[None, :] *
            (np.arange(count+1) / count)[:, None]
        )

        self._run(poses, side, False)

    def validate_pair(self, dq_by_side):

        q0 = self.sim.data.qpos.copy()
        deltas = {}

        for side in self.addresses:

            dq = np.asarray(
                dq_by_side.get(side, np.zeros(6)),
                dtype=float
            )

            if dq.shape != (6,) or not np.isfinite(dq).all():
                raise RuntimeError("Invalid joint movement")

            target = (
                q0[self.addresses[side]] + np.radians(dq)
            )

            lo, hi = self.model.jnt_range[
                self.joint_ids[side]
            ].T

            if np.any(target < lo) or np.any(target > hi):
                raise RuntimeError(
                    "Predicted joint outside display limits"
                )

            deltas[side] = np.radians(dq)

        largest = max(
            float(np.max(np.abs(np.degrees(v))))
            for v in deltas.values()
        )

        count = max(1, int(np.ceil(largest/.05)))

        poses = np.tile(q0, (count+1, 1))

        for side, delta in deltas.items():

            poses[:, self.addresses[side]] += (
                delta[None, :] *
                (np.arange(count+1)/count)[:, None]
            )

        self._run(poses, None, True)


if __name__ == "__main__":
    print("Compiled native geometry:", build_native_geometry())
