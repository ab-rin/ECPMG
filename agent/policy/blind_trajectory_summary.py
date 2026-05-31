"""
blind_trajectory_summary.py

Builds a compact, anonymized JSON-serialisable summary of recent episodes
using a TabularProPSBlinder. The summary is given to the LLM so it can
assign module weights without seeing any environment-specific information.

episodes format expected by build_blind_summary:
    list[list[tuple(state, action, reward, next_state)]]
"""
import json
import numpy as np
from collections import defaultdict
from typing import List, Tuple

from agent.policy.blinder import TabularProPSBlinder


def build_blind_summary(
    episodes: List[List[Tuple]],
    blinder: TabularProPSBlinder,
    episode_returns: List[float],
    max_sample_transitions: int = 12,
) -> dict:
    """
    Args:
        episodes:         list of episodes; each episode is a list of
                          (state, action, reward, next_state) tuples.
        blinder:          TabularProPSBlinder for anonymisation.
        episode_returns:  raw episodic returns (same length as episodes).
        max_sample_transitions: how many sample transitions to include.

    Returns:
        dict suitable for json.dumps().
    """
    all_rewards = [r for ep in episodes for _, _, r, _ in ep]
    all_lengths = [len(ep) for ep in episodes]

    # Rank-normalise returns
    returns = np.array(episode_returns, dtype=float)
    if len(returns) > 1 and not np.allclose(returns, returns[0]):
        order = np.argsort(np.argsort(returns))
        norm_scores = (order / max(1, len(returns) - 1)).tolist()
    else:
        norm_scores = [0.5] * len(returns)

    # Per-step reward bins
    bin_counts: dict = defaultdict(int)
    for ep in episodes:
        for _, _, r, _ in ep:
            b = blinder.reward_bin(float(r), all_rewards)
            bin_counts[b] += 1

    # State and action diversity
    anon_states_seen: set = set()
    anon_actions_used: set = set()
    for ep in episodes:
        for s, a, _, _ in ep:
            anon_states_seen.add(blinder.state_token(s))
            anon_actions_used.add(blinder.action_code(a))

    # Stochastic-looking (state, action) pairs: same (s,a) → different next_s
    sa_to_next: dict = defaultdict(set)
    for ep in episodes:
        for s, a, _, ns in ep:
            key = (blinder.state_token(s), blinder.action_code(a))
            sa_to_next[key].add(blinder.state_token(ns))
    stochastic_count = sum(1 for v in sa_to_next.values() if len(v) > 1)

    # Repeated bad-outcome anonymous states
    bad_state_counts: dict = defaultdict(int)
    for ep in episodes:
        for s, a, r, _ in ep:
            if blinder.reward_bin(float(r), all_rewards) == "very_low":
                bad_state_counts[blinder.state_token(s)] += 1
    repeated_bad = [
        {"anon_state": k, "very_low_count": v}
        for k, v in sorted(bad_state_counts.items(), key=lambda x: -x[1])[:5]
        if v >= 2
    ]

    # Sample anonymous transitions (first step of each of the first N episodes)
    sample_transitions = []
    for ep in episodes[:max_sample_transitions]:
        if ep:
            s, a, r, ns = ep[0]
            sample_transitions.append(
                {
                    "anon_state": blinder.state_token(s),
                    "action_code": blinder.action_code(a),
                    "reward_bin": blinder.reward_bin(float(r), all_rewards),
                    "anon_next_state": blinder.state_token(ns),
                }
            )

    return {
        "num_episodes": len(episodes),
        "score_is_rank_normalized": True,
        "reward_scale_hidden": True,
        "mean_episode_length": round(float(np.mean(all_lengths)), 1),
        "min_episode_length": int(np.min(all_lengths)),
        "max_episode_length": int(np.max(all_lengths)),
        "rank_normalized_scores": [round(s, 3) for s in norm_scores],
        "reward_bin_counts": dict(bin_counts),
        "unique_anonymous_states_visited": len(anon_states_seen),
        "unique_anonymous_actions_used": len(anon_actions_used),
        "stochastic_like_state_action_pairs": stochastic_count,
        "repeated_bad_transition_patterns": repeated_bad,
        "sample_anonymous_transitions": sample_transitions,
    }
