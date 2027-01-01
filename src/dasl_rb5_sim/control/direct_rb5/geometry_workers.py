"""Independent collision workers. No command or telemetry channels."""

import multiprocessing as mp

from multiprocessing.connection import wait
from types import SimpleNamespace

import signal
import time

from .common import SIDES, vector
from .geometry import HeadlessClearance


MODES = (*SIDES, "pair")


def signature(guard):

    """Confirm workers use the same compiled mappings and rules."""

    model = guard.scene.model

    return (
        model.nq,
        model.ngeom,
        tuple(guard.gate.pairs),
        tuple(
            tuple(guard.bridge.joint_ids[s])
            for s in SIDES
        ),
        tuple(
            tuple(guard.bridge.qpos_addresses[s])
            for s in SIDES
        ),
        model.jnt_range.tobytes(),
    )


def _worker(conn, mode, rotations, limits):

    # Let the parent handle operator interruption.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    try:

        guard = HeadlessClearance(
            rotations,
            joint_limits=limits,
        )

        conn.send(("ready", signature(guard)))

        while True:

            seq, q, dq = conn.recv()

            try:

                obs = {s: SimpleNamespace(q=q[s]) for s in SIDES}

                if mode == "serial":
                    guard.validate(obs, dq)
                else:
                    guard._seed(obs)
                    if mode == "pair":
                        guard.gate.validate_pair(dq)
                    else:
                        guard.gate.validate(mode, dq[mode])

            except Exception as exc:

                conn.send((seq, str(exc)))

            else:

                conn.send((seq, None))

    except EOFError:

        pass

    finally:

        conn.close()


class _Workers:

    def __init__(
        self,
        rotations,
        limits,
        expected,
        *,
        target=_worker,
        timeout_s=.030,
        startup_s=30.,
        modes=MODES,
    ):

        self.timeout_s = timeout_s
        self.modes = tuple(modes)
        if self.modes not in (MODES, ("serial",)):
            raise ValueError("invalid geometry worker modes")
        self.seq = 0
        self.fault = False
        self.children = {}

        # Workers must not inherit controller sockets or live threads.
        ctx = mp.get_context("spawn")

        try:

            for mode in self.modes:

                parent, child = ctx.Pipe()

                process = ctx.Process(
                    target=target,
                    args=(child, mode, rotations, limits),
                    daemon=True,
                )

                try:
                    process.start()
                except BaseException:
                    parent.close()
                    child.close()
                    raise

                child.close()

                self.children[mode] = (
                    parent,
                    process,
                )

            replies = self._collect(
                time.monotonic() + startup_s
            )

            if any(
                r != ("ready", expected)
                for r in replies.values()
            ):
                raise RuntimeError(
                    "geometry worker model mismatch"
                )

        except BaseException:

            self.close()
            raise

    def _collect(self, deadline):

        pending = {
            conn: mode
            for mode, (conn, _) in self.children.items()
        }

        replies = {}

        while pending:

            remaining = deadline-time.monotonic()

            if remaining <= 0:
                raise RuntimeError(
                    "geometry worker deadline exceeded"
                )

            ready = wait(
                list(pending),
                timeout=remaining,
            )

            if not ready:
                raise RuntimeError(
                    "geometry worker deadline exceeded"
                )

            for conn in ready:

                mode = pending.pop(conn)

                try:
                    replies[mode] = conn.recv()

                except (EOFError, OSError) as exc:

                    raise RuntimeError(
                        f"geometry worker {mode} disconnected"
                    ) from exc

        if time.monotonic() > deadline:
            raise RuntimeError(
                "geometry worker deadline exceeded"
            )

        return replies

    def validate(self, q, dq):

        if self.fault or set(self.children) != set(self.modes):
            raise RuntimeError(
                "geometry workers unavailable"
            )

        deadline = (
            time.monotonic() + self.timeout_s
        )

        self.seq += 1

        try:

            for conn, process in self.children.values():

                if not process.is_alive():
                    raise RuntimeError(
                        "geometry worker exited"
                    )

                conn.send((self.seq, q, dq))

            replies = self._collect(deadline)

            for mode in self.modes:

                seq, error = replies[mode]

                if seq != self.seq:
                    raise RuntimeError(
                        "geometry worker reply sequence mismatch"
                    )

                if error is not None:
                    raise RuntimeError(
                        f"geometry worker {mode}: {error}"
                    )

        except BaseException:

            self.fault = True
            raise

    def close(self):

        self.fault = True

        children, self.children = self.children, {}

        for conn, _ in children.values():
            conn.close()

        failures = []

        for _, process in children.values():

            process.join(.2)

            if process.is_alive():
                process.terminate()
                process.join(.2)

            if process.is_alive():
                process.kill()
                process.join(.2)

            if process.is_alive():
                failures.append(process.pid)
            else:
                process.close()

        if failures:
            raise RuntimeError(
                f"geometry worker cleanup failed: {failures}"
            )


class ParallelGeometry:

    """Preserve the parent for serial checks and separation bounds."""

    def __init__(self, serial):

        self.serial = serial

        self.workers = _Workers(
            serial.rotations,
            serial.joint_limits,
            signature(serial),
        )

    def __getattr__(self, name):

        return getattr(self.serial, name)

    def validate(self, observations, increments):

        if self.workers.fault:
            raise RuntimeError(
                "geometry workers unavailable"
            )

        # Keep existing single-arm and stationary validation.
        if set(increments) != set(SIDES):

            return self.serial.validate(
                observations,
                increments,
            )

        # Every worker receives the exact same snapshot.
        q = {
            s: vector(observations[s].q, 6)
            for s in SIDES
        }

        dq = {
            s: vector(increments[s], 6)
            for s in SIDES
        }

        # Preserve the parent state used by pair_separated().
        self.serial._seed({
            s: SimpleNamespace(q=q[s])
            for s in SIDES
        })

        self.workers.validate(q, dq)

    def close(self):

        self.workers.close()



class SingleWorkerGeometry(ParallelGeometry):
    """Execute unchanged serial collision checks in one process."""

    def __init__(self, serial):
        self.serial = serial
        self.workers = _Workers(
            serial.rotations,
            serial.joint_limits,
            signature(serial),
            modes=("serial",)
        )
        self._idle_key = None

    def validate(self, observations, increments):
        if (
            self.workers.fault
            or set(self.workers.children) != {"serial"}
            or not all(
                proc.is_alive()
                for _, proc in self.workers.children.values()
            )
        ):
            raise RuntimeError("geometry worker unavailable")

        if not set(increments).issubset(SIDES):
            raise RuntimeError("invalid geometry arm")

        q = {
            s: vector(observations[s].q, 6)
            for s in SIDES
        }

        dq = {
            s: vector(increments[s], 6)
            for s in increments
        }

        self.serial._seed({
            s: SimpleNamespace(q=q[s])
            for s in SIDES
        })

        # Reuse only identical stationary configurations.
        # Moving proposals always receive a new validation.
        key = (
            tuple(q[s].tobytes() for s in SIDES)
            if not dq else None
        )

        if key is not None and key == self._idle_key:
            return

        self._idle_key = None
        self.workers.validate(q, dq)
        self._idle_key = key
