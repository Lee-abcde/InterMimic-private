import torch


def reset_trial_stats(env_ids, human_error_sums, object_error_sums, error_steps):
    """Clear per-environment accumulators before the next trial."""
    human_error_sums[env_ids] = 0
    object_error_sums[env_ids] = 0
    error_steps[env_ids] = 0


def finalize_trials(
    reset_ids,
    data_ids,
    progress,
    human_error_sums,
    object_error_sums,
    error_steps,
    max_execution_steps,
    best_human_errors,
    best_object_errors,
):
    """Compare independent completed trials with each sequence's best result."""
    metrics_updated = False

    for env_id in reset_ids:
        trial_error_steps = error_steps[env_id]
        if trial_error_steps <= 0:
            continue

        seq_id = data_ids[env_id]
        curr_steps = progress[env_id]
        curr_human_error = human_error_sums[env_id] / trial_error_steps.float()
        curr_object_error = object_error_sums[env_id] / trial_error_steps.float()

        longer_trial = max_execution_steps[seq_id] < curr_steps
        equal_length_better_error = torch.logical_and(
            max_execution_steps[seq_id] == curr_steps,
            best_human_errors[seq_id] + best_object_errors[seq_id]
            > curr_human_error + curr_object_error,
        )

        if longer_trial or equal_length_better_error:
            max_execution_steps[seq_id] = curr_steps
            best_human_errors[seq_id] = curr_human_error
            best_object_errors[seq_id] = curr_object_error
            metrics_updated = True

    reset_trial_stats(reset_ids, human_error_sums, object_error_sums, error_steps)
    return metrics_updated
