"""Unit tests for the reusable motion-limit helper."""

import unittest

from dasl_arms_sim.core.soft_limits import (
    MotionRejected,
    find_safe_step,
)


class SoftLimitTests(unittest.TestCase):

    def test_valid_full_motion(self):
        result = find_safe_step(lambda fraction: fraction)

        self.assertFalse(result.limited)
        self.assertEqual(result.fraction, 1.0)
        self.assertIsNone(result.warning)

    def test_joint_limit_clamps_motion(self):
        def evaluate(fraction):
            if fraction > 0.6:
                raise MotionRejected("RB5 base joint limit")
            return {"position": fraction}

        result = find_safe_step(evaluate)

        self.assertTrue(result.limited)
        self.assertLessEqual(result.fraction, 0.6)
        self.assertGreater(result.fraction, 0.59)
        self.assertEqual(
            result.warning,
            "RB5 base joint limit",
        )

    def test_no_valid_progress_holds_start(self):
        def evaluate(fraction):
            if fraction > 0.0:
                raise MotionRejected("Clearance below 50 mm")
            return {"position": 0.0}

        result = find_safe_step(evaluate)

        self.assertTrue(result.limited)
        self.assertEqual(result.fraction, 0.0)
        self.assertEqual(result.candidate["position"], 0.0)

    def test_invalid_start_is_not_ignored(self):
        def evaluate(fraction):
            raise MotionRejected("Invalid starting pose")

        with self.assertRaises(MotionRejected):
            find_safe_step(evaluate)

    def test_unexpected_fault_propagates(self):
        def evaluate(fraction):
            raise RuntimeError("Planner failure")

        with self.assertRaises(RuntimeError):
            find_safe_step(evaluate)


if __name__ == "__main__":
    unittest.main()


class CandidateIsolationTests(unittest.TestCase):
    def test_retains_last_valid_candidate(self):
        shared = {"position": None}

        def evaluate(fraction):
            shared["position"] = fraction
            if fraction > 0.4:
                raise MotionRejected("Joint limit")
            return {"position": fraction}

        result = find_safe_step(evaluate)

        self.assertLessEqual(result.fraction, 0.4)
        self.assertEqual(
            result.candidate["position"],
            result.fraction,
        )

    def test_candidate_is_not_live_state(self):
        accepted_state = {"position": 0.0}

        def evaluate(fraction):
            candidate = accepted_state.copy()
            candidate["position"] = fraction

            if fraction > 0.5:
                raise MotionRejected("Joint limit")

            return candidate

        result = find_safe_step(evaluate)

        self.assertEqual(accepted_state["position"], 0.0)
        self.assertLessEqual(result.candidate["position"], 0.5)
