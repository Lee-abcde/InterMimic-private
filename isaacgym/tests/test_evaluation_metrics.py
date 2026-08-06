import torch
import unittest

from intermimic.env.tasks.evaluation_metrics import finalize_trials


def _make_task(num_envs=2, num_motions=1):
    class TaskState:
        def finalize(self, reset_ids):
            return finalize_trials(
                reset_ids,
                self.data_id,
                self.progress_buf,
                self._human_pose_error_sum_per_env,
                self._object_pose_error_sum_per_env,
                self._pose_error_steps_per_env,
                self._max_execution_steps,
                self._best_human_pose_error_per_seq,
                self._best_object_pose_error_per_seq,
            )

    task = TaskState()
    task._human_pose_error_sum_per_env = torch.zeros(num_envs)
    task._object_pose_error_sum_per_env = torch.zeros(num_envs)
    task._pose_error_steps_per_env = torch.zeros(num_envs, dtype=torch.long)
    task._max_execution_steps = torch.zeros(num_motions, dtype=torch.long)
    task._best_human_pose_error_per_seq = torch.full((num_motions,), 1e6)
    task._best_object_pose_error_per_seq = torch.full((num_motions,), 1e6)
    task.data_id = torch.zeros(num_envs, dtype=torch.long)
    task.progress_buf = torch.zeros(num_envs, dtype=torch.long)
    return task


class EvaluationMetricsTest(unittest.TestCase):
    def test_simultaneous_trials_of_same_motion_remain_independent(self):
        task = _make_task()
        task._human_pose_error_sum_per_env[:] = torch.tensor([0.30, 0.03])
        task._object_pose_error_sum_per_env[:] = torch.tensor([0.60, 0.06])
        task._pose_error_steps_per_env[:] = 3
        task.progress_buf[:] = 10

        updated = task.finalize(torch.tensor([0, 1]))

        self.assertTrue(updated)
        self.assertEqual(task._max_execution_steps[0].item(), 10)
        self.assertTrue(torch.isclose(task._best_human_pose_error_per_seq[0], torch.tensor(0.01)))
        self.assertTrue(torch.isclose(task._best_object_pose_error_per_seq[0], torch.tensor(0.02)))

    def test_longer_trial_wins_before_error_tiebreaker(self):
        task = _make_task(num_envs=1)
        task._max_execution_steps[0] = 10
        task._best_human_pose_error_per_seq[0] = 0.01
        task._best_object_pose_error_per_seq[0] = 0.02
        task._human_pose_error_sum_per_env[0] = 5.0
        task._object_pose_error_sum_per_env[0] = 10.0
        task._pose_error_steps_per_env[0] = 5
        task.progress_buf[0] = 11

        task.finalize(torch.tensor([0]))

        self.assertEqual(task._max_execution_steps[0].item(), 11)
        self.assertTrue(torch.isclose(task._best_human_pose_error_per_seq[0], torch.tensor(1.0)))
        self.assertTrue(torch.isclose(task._best_object_pose_error_per_seq[0], torch.tensor(2.0)))

    def test_equal_length_uses_combined_error_and_clears_trial_stats(self):
        task = _make_task(num_envs=1)
        task._max_execution_steps[0] = 10
        task._best_human_pose_error_per_seq[0] = 0.20
        task._best_object_pose_error_per_seq[0] = 0.30
        task._human_pose_error_sum_per_env[0] = 0.30
        task._object_pose_error_sum_per_env[0] = 0.60
        task._pose_error_steps_per_env[0] = 3
        task.progress_buf[0] = 10

        task.finalize(torch.tensor([0]))

        self.assertTrue(torch.isclose(task._best_human_pose_error_per_seq[0], torch.tensor(0.10)))
        self.assertTrue(torch.isclose(task._best_object_pose_error_per_seq[0], torch.tensor(0.20)))
        self.assertEqual(task._human_pose_error_sum_per_env[0].item(), 0)
        self.assertEqual(task._object_pose_error_sum_per_env[0].item(), 0)
        self.assertEqual(task._pose_error_steps_per_env[0].item(), 0)


if __name__ == "__main__":
    unittest.main()
