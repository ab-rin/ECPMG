from world.discrete_state_general_world import DiscreteStateGeneralWorld
from agent.llm_num_optim_q_table_blinded import LLMNumOptimQTableBlindedAgent
from jinja2 import Environment, FileSystemLoader
import os
import traceback
import numpy as np


def run_training_loop(
    task,
    num_episodes,
    gym_env_name,
    render_mode,
    logdir,
    dim_actions,
    dim_states,
    max_traj_count,
    max_traj_length,
    template_dir,
    llm_si_template_name,
    llm_output_conversion_template_name,
    llm_model_name,
    num_evaluation_episodes,
    warmup_episodes,
    warmup_dir,
    optimum=1000,
    env_kwargs=None,
    blinder_seed=0,
    # Accept (and ignore) unused kwargs that callers may pass.
    **kwargs,
):
    assert task == "dist_state_llm_num_optim_blinded"

    jinja2_env = Environment(loader=FileSystemLoader(template_dir))
    llm_si_template = jinja2_env.get_template(llm_si_template_name)
    llm_output_conversion_template = jinja2_env.get_template(
        llm_output_conversion_template_name
    )

    world = DiscreteStateGeneralWorld(
        gym_env_name,
        render_mode,
        max_traj_length,
        env_kwargs=env_kwargs,
    )

    agent = LLMNumOptimQTableBlindedAgent(
        logdir,
        dim_actions,
        dim_states,
        max_traj_count,
        max_traj_length,
        llm_si_template,
        llm_output_conversion_template,
        llm_model_name,
        num_evaluation_episodes,
        optimum,
        env_kwargs=env_kwargs,
        blinder_seed=blinder_seed,
    )

    print("init done")

    if not warmup_dir:
        warmup_dir = f"{logdir}/warmup"
        os.makedirs(warmup_dir, exist_ok=True)
        agent.random_warmup(world, warmup_dir, warmup_episodes)
    else:
        # Load only the parameter/reward buffer; traj buffer will be empty for
        # the first iteration (the blinder handles missing trajectories gracefully).
        agent.replay_buffer.load(warmup_dir)

    overall_log_file = open(f"{logdir}/overall_log.txt", "w")
    overall_log_file.write(
        "Iteration, CPU Time, API Time, Total Episodes, Total Steps, Total Reward\n"
    )
    overall_log_file.flush()

    for episode in range(num_episodes):
        print(f"Episode: {episode}")
        curr_episode_dir = f"{logdir}/episode_{episode}"
        os.makedirs(curr_episode_dir, exist_ok=True)

        for trial_idx in range(5):
            try:
                cpu_time, api_time, total_episodes, total_steps, total_reward = (
                    agent.train_policy(world, curr_episode_dir)
                )
                overall_log_file.write(
                    f"{episode + 1}, {cpu_time}, {api_time}, "
                    f"{total_episodes}, {total_steps}, {total_reward}\n"
                )
                overall_log_file.flush()
                print(f"{trial_idx + 1}th trial attempt succeeded in training")
                break
            except Exception as e:
                print(
                    f"{trial_idx + 1}th trial attempt failed with error in training: {e}"
                )
                traceback.print_exc()
                if trial_idx == 4:
                    print(f"All 5 trials failed. Training terminated.")
                    overall_log_file.close()
                    exit(1)

    overall_log_file.close()
