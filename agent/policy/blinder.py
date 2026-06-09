import numpy as np
import random
from typing import Any, List, Tuple


class TabularProPSBlinder:
    """
    Hides environment-specific state/action information from the LLM.

    Real environment:
        state = 36, action = 0, reward = -100

    LLM-visible:
        state = S17, action = 2, reward = very_low

    For tabular ProPS:
        params[public_state_id] = public_action_code

    After the LLM proposes public params, we decode them back to real actions.
    """

    def __init__(
        self,
        states: List[Any],
        actions: List[Any],
        seed: int = 0,
        reward_binning: bool = True,
    ):
        self.states = list(states)
        self.actions = list(actions)
        self.reward_binning = reward_binning

        rng = random.Random(seed)

        public_state_ids = list(range(len(self.states)))
        rng.shuffle(public_state_ids)

        public_action_ids = list(range(len(self.actions)))
        rng.shuffle(public_action_ids)

        self.real_state_key_to_public = {}
        self.public_to_real_state_index = {}

        for real_index, state in enumerate(self.states):
            key = self._key(state)
            public_id = public_state_ids[real_index]
            self.real_state_key_to_public[key] = public_id
            self.public_to_real_state_index[public_id] = real_index

        self.real_action_key_to_public = {}
        self.public_to_real_action_value = {}

        for real_action in self.actions:
            real_key = self._key(real_action)
            public_id = public_action_ids[len(self.real_action_key_to_public)]
            self.real_action_key_to_public[real_key] = public_id
            self.public_to_real_action_value[public_id] = real_action

    def _key(self, x: Any):
        """
        Make states/actions hashable and stable.
        Works for ints, floats, numpy arrays, tuples, and lists.
        """
        arr = np.asarray(x)

        if arr.shape == ():
            val = arr.item()
            if isinstance(val, (int, np.integer)):
                return ("int", int(val))
            if isinstance(val, (float, np.floating)):
                return ("float", round(float(val), 8))
            return ("scalar", str(val))

        if np.issubdtype(arr.dtype, np.number):
            return ("array", tuple(np.round(arr.reshape(-1).astype(float), 8)))

        return ("repr", repr(x))

    def public_action_codes(self):
        return list(range(len(self.actions)))

    def state_token(self, real_state):
        public_id = self.real_state_key_to_public[self._key(real_state)]
        return f"S{public_id}"

    def action_code(self, real_action):
        return self.real_action_key_to_public[self._key(real_action)]

    def real_state_from_token(self, state_token: str):
        """
        Decode an anonymous token like S17 back to the real state index.
        This is only used by the learner after the LLM response is parsed; the
        prompt still sees anonymous tokens only.
        """
        if not isinstance(state_token, str) or not state_token.startswith("S"):
            raise ValueError(f"Invalid anonymous state token: {state_token}")
        public_id = int(state_token[1:])
        return self.public_to_real_state_index[public_id]

    def real_action_from_code(self, action_code):
        public_id = int(round(float(action_code)))
        public_id = max(0, min(public_id, len(self.actions) - 1))
        return self.public_to_real_action_value[public_id]

    def reward_bin(self, reward, all_rewards):
        """
        Hide exact reward scale.
        This prevents obvious leakage like CliffWalking's -100 reward while
        preserving rare catastrophic outcomes when most steps share one reward.
        """
        if not self.reward_binning:
            return str(float(reward))

        if len(all_rewards) < 4:
            if reward < 0:
                return "low"
            if reward == 0:
                return "neutral"
            return "high"

        rewards = np.asarray(all_rewards, dtype=float)
        unique = np.unique(np.round(rewards, 8))

        if len(unique) <= 4:
            idx = int(np.where(unique == round(float(reward), 8))[0][0])
            if len(unique) == 1:
                return "medium"
            if len(unique) == 2:
                return ["very_low", "medium"][idx]
            if len(unique) == 3:
                return ["very_low", "medium", "high"][idx]
            return ["very_low", "low", "medium", "high"][idx]

        q10 = np.quantile(rewards, 0.10)
        q40 = np.quantile(rewards, 0.40)
        q70 = np.quantile(rewards, 0.70)

        if reward <= q10:
            return "very_low"
        if reward <= q40:
            return "low"
        if reward <= q70:
            return "medium"
        return "high"

    def real_params_to_public(self, real_params):
        """
        Convert real Q-table policy params into public anonymous params.

        real_params[real_state_index] = real_action
        public_params[public_state_id] = public_action_code
        """
        real_params = np.asarray(real_params).reshape(-1)

        if len(real_params) != len(self.states):
            raise ValueError(
                f"Expected {len(self.states)} params, got {len(real_params)}"
            )

        public_params = np.zeros(len(self.states), dtype=int)

        for real_index, real_action in enumerate(real_params):
            real_state = self.states[real_index]
            public_state_id = self.real_state_key_to_public[self._key(real_state)]

            # Most tabular policies use integer action ids.
            real_action_int = int(round(float(real_action)))
            public_action_id = self.real_action_key_to_public[self._key(real_action_int)]

            public_params[public_state_id] = public_action_id

        return public_params

    def public_params_to_real(self, public_params):
        """
        Convert LLM-output public anonymous params back into real Q-table params.

        public_params[public_state_id] = public_action_code
        real_params[real_state_index] = real_action
        """
        public_params = np.asarray(public_params).reshape(-1)

        if len(public_params) != len(self.states):
            raise ValueError(
                f"Expected {len(self.states)} params, got {len(public_params)}"
            )

        real_params = np.zeros(len(self.states), dtype=float)

        for public_state_id, public_action in enumerate(public_params):
            real_state_index = self.public_to_real_state_index[public_state_id]

            public_action_id = int(round(float(public_action)))
            public_action_id = max(0, min(public_action_id, len(self.actions) - 1))

            real_action = self.public_to_real_action_value[public_action_id]
            real_params[real_state_index] = float(real_action)

        return real_params

    def _unpack_step(self, step):
        """
        Repo ReplayBuffer usually stores (state, action, reward).
        This also supports dict-style steps if you later change the buffer.
        """
        if isinstance(step, dict):
            return step["state"], step["action"], step["reward"]

        if isinstance(step, (tuple, list)) and len(step) >= 3:
            return step[0], step[1], step[2]

        raise ValueError(f"Cannot unpack trajectory step: {step}")

    def _rank_scores(self, returns):
        """
        Hide exact episodic reward scale but preserve ordering.
        Higher real return -> higher public score.
        """
        returns = np.asarray(returns, dtype=float)

        if len(returns) == 0:
            return []

        if len(returns) == 1 or np.allclose(returns, returns[0]):
            return [0.5 for _ in returns]

        order = np.argsort(np.argsort(returns))
        return (order / max(1, len(returns) - 1)).tolist()

    def format_examples(
        self,
        replay_buffer,
        traj_buffer,
        max_steps_per_traj: int = 80,
    ):
        """
        Build the anonymized text that will be given to the LLM.
        """
        all_parameters = []
        all_returns = []

        for weights, reward in replay_buffer.buffer:
            all_parameters.append(np.asarray(weights).reshape(-1))
            all_returns.append(float(reward))

        public_scores = self._rank_scores(all_returns)

        all_step_rewards = []
        for traj in traj_buffer.buffer:
            for step in traj:
                _, _, reward = self._unpack_step(step)
                all_step_rewards.append(float(reward))

        text = ""
        text += "The following examples are from an UNKNOWN finite decision process.\n"
        text += "State identities, action meanings, environment name, map, coordinates, and exact per-step reward scale are hidden.\n"
        text += "Each params[i] controls anonymous state S{i}.\n"
        text += f"Allowed abstract action codes are integers in {self.public_action_codes()}.\n"
        text += "Higher f(params) is better. f(params) is a rank-normalized score, not the raw environment reward.\n\n"

        for idx, real_params in enumerate(all_parameters):
            public_params = self.real_params_to_public(real_params)
            score = public_scores[idx]

            line = f"Example {idx}:\n"
            for i, val in enumerate(public_params):
                line += f"params[{i}]: {int(val)}; "
            line += f"f(params): {score:.3f}\n"

            if idx < len(traj_buffer.buffer):
                traj = traj_buffer.buffer[idx]
                line += "Sampled trajectory under these params:\n"

                for t, step in enumerate(traj[:max_steps_per_traj]):
                    state, action, reward = self._unpack_step(step)

                    line += (
                        f"t={t}, "
                        f"s={self.state_token(state)}, "
                        f"a={self.action_code(action)}, "
                        f"r={self.reward_bin(float(reward), all_step_rewards)}\n"
                    )

                if len(traj) > max_steps_per_traj:
                    line += f"... truncated after {max_steps_per_traj} steps\n"

            line += "\n"
            text += line

        return text

    def blind_environment_description(self):
        return (
            "This is an unknown finite decision process. "
            "The environment name, state meanings, action meanings, map/geometry, "
            "transition structure, and exact per-step reward scale are intentionally hidden. "
            "Use only the anonymous params, rank-normalized scores, and sampled trajectories."
        )
