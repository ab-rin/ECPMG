from agent.policy.q_table import QTable
from agent.policy.replay_buffer import EpisodeRewardBufferNoBias, EpisodeTrajBuffer
from agent.policy.llm_brain_linear_policy import LLMBrain
from agent.policy.blinder import TabularProPSBlinder
from world.base_world import BaseWorld
import numpy as np
import re
import time


class LLMNumOptimQTableBlindedAgent:
    """
    ProPS-LLM tabular agent with a TabularProPSBlinder in front of the LLM.

    The blinder:
      - randomises state/action identities so the LLM cannot recognise the environment.
      - bins per-step rewards so exact reward magnitudes are hidden.
      - rank-normalises episodic returns so the raw reward scale is hidden.

    The LLM proposes anonymous public params; the blinder decodes them back to real
    Q-table actions before the policy is executed.
    """

    def __init__(
        self,
        logdir,
        actions,
        states,
        max_traj_count,
        max_traj_length,
        llm_si_template,
        llm_output_conversion_template,
        llm_model_name,
        num_evaluation_episodes,
        optimum,
        env_kwargs=None,
        blinder_seed=0,
    ):
        self.start_time = time.process_time()
        self.api_call_time = 0
        self.total_steps = 0
        self.total_episodes = 0
        self.actions = actions
        self.states = states
        self.optimum = optimum
        self.env_kwargs = env_kwargs

        self.q_table = QTable(actions=actions, states=states)
        self.replay_buffer = EpisodeRewardBufferNoBias(max_size=max_traj_count)
        self.traj_buffer = EpisodeTrajBuffer(max_size=max_traj_count)

        # Flatten action list the same way QTable does.
        flat_actions = actions[0] if len(actions) == 1 else list(
            __import__("itertools").product(*actions)
        )
        flat_states = self.q_table.states  # already flattened by QTable.__init__

        self.blinder = TabularProPSBlinder(
            states=flat_states,
            actions=flat_actions,
            seed=blinder_seed,
        )

        self.llm_brain = LLMBrain(
            llm_si_template, llm_output_conversion_template, llm_model_name
        )
        self.logdir = logdir
        self.num_evaluation_episodes = num_evaluation_episodes
        self.training_episodes = 0
        self.rank = len(self.q_table.mapping)

    # ------------------------------------------------------------------
    # Rollout
    # ------------------------------------------------------------------

    def rollout_episode(self, world: BaseWorld, logging_file, record=True):
        state = world.reset()
        logging_file.write("state | action | reward\n")
        done = False
        if record:
            self.traj_buffer.start_new_episode()
        while not done:
            action = self.q_table.get_action(state)
            action = int(np.asarray(action).item())
            next_state, reward, done = world.step(action)
            logging_file.write(f"{state} | {action} | {reward}\n")
            if record:
                self.traj_buffer.add_step(state, action, reward)
            state = next_state
            self.total_steps += 1
        logging_file.write(f"Total reward: {world.get_accu_reward()}\n")
        self.total_episodes += 1
        return world.get_accu_reward()

    # ------------------------------------------------------------------
    # Warmup
    # ------------------------------------------------------------------

    def random_warmup(self, world: BaseWorld, logdir, num_episodes):
        for episode in range(num_episodes):
            self.q_table.initialize_policy()
            print(f"Rolling out warmup episode {episode}...")
            logging_filename = f"{logdir}/warmup_rollout_{episode}.txt"
            with open(logging_filename, "w") as logging_file:
                result = self.rollout_episode(world, logging_file, record=True)
            self.replay_buffer.add(
                np.array(
                    [self.q_table.mapping[i] for i in range(len(self.q_table.mapping))]
                ),
                result,
            )
            print(f"Result: {result}")

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def train_policy(self, world: BaseWorld, logdir):

        def parse_parameters(input_text):
            # Parse "params[i]: v; ..." from the LLM's first line,
            # then decode public action codes -> real actions via blinder.
            s = input_text.split("\n")[0]
            print("LLM response (line 1):", s)
            pattern = re.compile(r"params\[(\d+)\]:\s*([+-]?\d+(?:\.\d+)?)")
            matches = pattern.findall(s)
            results = [float(m[1]) for m in matches]
            print("Parsed public params:", results)
            assert len(results) == self.rank, (
                f"Expected {self.rank} params, got {len(results)}"
            )
            public_params = np.array(results).reshape((self.rank,))
            return self.blinder.public_params_to_real(public_params)

        # Build the anonymised example string for the LLM.
        examples_str = self.blinder.format_examples(self.replay_buffer, self.traj_buffer)

        print("Updating the policy...")
        new_parameter_list, reasoning, api_time = (
            self.llm_brain.llm_update_parameters_num_optim(
                examples_str,
                parse_parameters,
                self.training_episodes,
                self.rank,
                # Optimum is 1.0 in rank-normalised space.
                optimum=1.0,
                actions=[self.blinder.public_action_codes()],
            )
        )
        self.api_call_time += api_time

        self.q_table.update_policy(new_parameter_list)

        with open(f"{logdir}/parameters.txt", "w") as f:
            f.write(str(self.q_table.mapping))
        with open(f"{logdir}/parameters_reasoning.txt", "w") as f:
            f.write(reasoning)
        print("Policy updated!")

        print(f"Rolling out episode {self.training_episodes}...")
        results = []
        with open(f"{logdir}/training_rollout.txt", "w") as logging_file:
            for idx in range(self.num_evaluation_episodes):
                result = self.rollout_episode(world, logging_file, record=(idx == 0))
                results.append(result)
        print(f"Results: {results}")
        result = float(np.mean(results))

        self.replay_buffer.add(
            np.array(
                [self.q_table.mapping[i] for i in range(len(self.q_table.mapping))]
            ),
            result,
        )

        self.training_episodes += 1

        return (
            time.process_time() - self.start_time,
            self.api_call_time,
            self.total_episodes,
            self.total_steps,
            result,
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_policy(self, world: BaseWorld, logdir):
        results = []
        for idx in range(self.num_evaluation_episodes):
            logging_filename = f"{logdir}/evaluation_rollout_{idx}.txt"
            with open(logging_filename, "w") as logging_file:
                result = self.rollout_episode(world, logging_file, record=False)
            results.append(result)
        return results
