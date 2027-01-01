import time
import numpy as np
from dasl_rb5_sim._teleop.rb5 import RB5

class ReadyDriver(RB5):
    def is_moving(self):
        """Fail closed if CB06 state telemetry fails."""
        result, state = self.robot.get_robot_state(
            self.rc, 2.0
        )
        if result.type() != self.rb.ReturnType.Success:
            raise RuntimeError("CB06 robot-state telemetry failed")
        return state == self.rb.RobotState.Moving

    def wait_until_stopped(self, timeout_s):
        """Wait for controller-reported idle; reject telemetry faults."""
        deadline = time.monotonic() + float(timeout_s)
        while True:
            if not self.is_moving():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    def move_j(self, q, speed, acc, timeout_s):
        """Move joints without treating missing acknowledgments as success.

        Completion must still be followed by independent encoder
        verification by the higher-level ready-pose supervisor.
        """
        q = np.asarray(q, dtype=float)

        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite joint angles")

        parameters = (speed, acc, timeout_s)
        if any(
            not np.isfinite(float(value)) or float(value) <= 0
            for value in parameters
        ):
            raise ValueError("Invalid motion parameters")

        started_at = time.monotonic()

        def success(result):
            return result.type() == self.rb.ReturnType.Success

        def stop_or_raise(reason):
            try:
                result = self.robot.task_stop(self.rc, 2.0)
                if not success(result):
                    raise RuntimeError("task_stop rejected")

                if not self.wait_until_stopped(10.0):
                    raise RuntimeError("stop not confirmed")

            except Exception as exc:
                raise RuntimeError(
                    f"{reason}; STOP NOT VERIFIED: {exc}"
                ) from exc

            raise RuntimeError(
                f"{reason}; controller reports stopped"
            )

        result = self.robot.flush(self.rc)
        if result is not None and not success(result):
            raise RuntimeError("CB06 flush failed")

        result = self.robot.move_j(
            self.rc,
            q,
            float(speed),
            float(acc),
            2.0,
        )

        if not success(result):
            stop_or_raise("CB06 rejected move_j")

        result = self.robot.wait_for_move_started(
            self.rc, 0.5
        )

        if not success(result):
            stop_or_raise("Motion-start acknowledgment missing")

        try:
            completed = self.wait_until_stopped(
                float(timeout_s)
            )
        except Exception as exc:
            stop_or_raise(
                f"CB06 motion-state monitoring failed: {exc}"
            )

        if not completed:
            stop_or_raise("CB06 movement timed out")

        self.check_errors()

        return True, time.monotonic() - started_at
