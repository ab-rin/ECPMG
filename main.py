import os
import yaml
import argparse
from dotenv import load_dotenv
from runner import llm_num_optim_runner
from runner import llm_num_optim_semantics_runner
from runner import llm_num_optim_blinded_runner
from runner import ecmpg_runner
from runner import ecmpg_ppo_runner
from runner import ecmpg_ppo_prior_runner
import gym_maze
import gym_navigation
from envs import nim, pong


def main():
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/frozenlake/frozenlake_props.yaml",
        help="Path to the config file",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if config["task"] in ["cont_space_llm_num_optim", "cont_space_llm_num_optim_rndm_proj", "dist_state_llm_num_optim"]:
        llm_num_optim_runner.run_training_loop(**config)
    elif config["task"] in ["dist_state_llm_num_optim_semantics", "cont_state_llm_num_optim_semantics"]:
        llm_num_optim_semantics_runner.run_training_loop(**config)
    elif config["task"] == "dist_state_llm_num_optim_blinded":
        llm_num_optim_blinded_runner.run_training_loop(**config)
    elif config["task"] == "ecmpg_blinded":
        ecmpg_runner.run_training_loop(**config)
    elif config["task"] == "ecmpg_ppo_blinded":
        ecmpg_ppo_runner.run_training_loop(**config)
    elif config["task"] == "ecmpg_ppo_prior_blinded":
        ecmpg_ppo_prior_runner.run_training_loop(**config)
    else:
        raise ValueError(f"Task {config['task']} not recognized.")


if __name__ == "__main__":
    main()
