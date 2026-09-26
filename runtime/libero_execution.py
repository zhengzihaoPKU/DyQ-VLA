from __future__ import annotations
import numpy as np


def make_environment(suite_name, task_id, initial_index, seed=7):
    from pathlib import Path
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    environment = OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file), camera_heights=256, camera_widths=256)
    environment.seed(seed)
    environment.reset()
    observation = environment.set_init_state(suite.get_task_init_states(task_id)[initial_index])
    for _ in range(10):
        observation, _, _, _ = environment.step([0., 0., 0., 0., 0., 0., -1.])
    return environment, observation, task.language


def policy_observation(observation, prompt):
    quaternion = np.asarray(observation['robot0_eef_quat'], dtype=float)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[3] < 0:
        quaternion = -quaternion
    norm = np.linalg.norm(quaternion[:3])
    axis_angle = np.zeros(3) if norm < 1e-12 else quaternion[:3] * (2. * np.arctan2(norm, quaternion[3]) / norm)
    state = np.concatenate((observation['robot0_eef_pos'], axis_angle, observation['robot0_gripper_qpos'])).astype(np.float32)
    return {'observation/image': np.asarray(observation['agentview_image'], dtype=np.uint8), 'observation/wrist_image': np.asarray(observation['robot0_eye_in_hand_image'], dtype=np.uint8), 'observation/state': state, 'prompt': prompt}


def execute_chunk(environment, observation, commands, *, remaining_steps, h):
    applied, success = [], False
    for command in commands[:min(h, remaining_steps)]:
        actual = np.asarray(command, dtype=np.float64).copy()
        if not np.isfinite(actual).all() or np.any(np.abs(actual) > 1. + 1e-12):
            raise ValueError('commands must be bounded before sending them to LIBERO')
        observation, _, done, _ = environment.step(actual.tolist())
        applied.append(actual)
        success = bool(done)
        if success:
            break
    return observation, np.asarray(applied).reshape(-1, commands.shape[1]), success
