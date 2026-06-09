"""
blind_mdp_summary.py

Builds a richer anonymous empirical-MDP summary for local LLM policy priors.
The summary hides environment identity, coordinates, action meanings, and exact
reward values, while preserving enough state-action evidence for causal advice.
"""

from collections import defaultdict
from typing import List, Tuple

import numpy as np

from agent.policy.blinder import TabularProPSBlinder


def _rank_scores(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return []
    if len(values) == 1 or np.allclose(values, values[0]):
        return [0.5 for _ in values]
    order = np.argsort(np.argsort(values))
    return (order / max(1, len(values) - 1)).tolist()


def _normalized_rewards(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return []
    v_min = float(values.min())
    v_max = float(values.max())
    if np.isclose(v_min, v_max):
        return [0.5 for _ in values]
    return ((values - v_min) / (v_max - v_min)).tolist()


def build_empirical_mdp_summary(
    episodes: List[List[Tuple]],
    blinder: TabularProPSBlinder,
    episode_returns: List[float],
    max_pairs: int = 80,
    max_successors_per_pair: int = 6,
) -> dict:
    all_rewards = [float(r) for ep in episodes for _, _, r, _ in ep]
    norm_rewards = _normalized_rewards(all_rewards)
    score_by_ep = _rank_scores(episode_returns)
    lengths = [len(ep) for ep in episodes]
    reward_idx = 0

    pair_stats = defaultdict(
        lambda: {
            "visits": 0,
            "reward_bins": defaultdict(int),
            "normalized_rewards": [],
            "next_states": defaultdict(int),
            "episode_scores": [],
            "positions": [],
        }
    )
    state_visits = defaultdict(int)
    action_visits = defaultdict(int)

    for ep_idx, ep in enumerate(episodes):
        ep_score = score_by_ep[ep_idx] if ep_idx < len(score_by_ep) else 0.5
        ep_len = max(1, len(ep))
        for t, (s, a, r, ns) in enumerate(ep):
            s_tok = blinder.state_token(s)
            a_code = blinder.action_code(a)
            ns_tok = blinder.state_token(ns)
            key = (s_tok, a_code)

            item = pair_stats[key]
            item["visits"] += 1
            item["reward_bins"][blinder.reward_bin(float(r), all_rewards)] += 1
            item["normalized_rewards"].append(float(norm_rewards[reward_idx]))
            item["next_states"][ns_tok] += 1
            item["episode_scores"].append(float(ep_score))
            item["positions"].append(float(t / ep_len))
            state_visits[s_tok] += 1
            action_visits[str(a_code)] += 1
            reward_idx += 1

    rows = []
    for (s_tok, a_code), item in pair_stats.items():
        visits = item["visits"]
        successors = sorted(
            item["next_states"].items(), key=lambda x: (-x[1], x[0])
        )[:max_successors_per_pair]
        reward_bins = dict(sorted(item["reward_bins"].items()))
        row_norm_rewards = np.asarray(item["normalized_rewards"], dtype=float)
        scores = item["episode_scores"]
        rows.append(
            {
                "anon_state": s_tok,
                "action_code": int(a_code),
                "visits": int(visits),
                "reward_bin_counts": reward_bins,
                "normalized_reward_stats": {
                    "mean": round(float(np.mean(row_norm_rewards)), 3),
                    "min": round(float(np.min(row_norm_rewards)), 3),
                    "max": round(float(np.max(row_norm_rewards)), 3),
                    "very_low_fraction": round(
                        float(np.mean(row_norm_rewards <= 0.05)), 3
                    ),
                },
                "successor_counts": [
                    {"anon_next_state": ns, "count": int(c)}
                    for ns, c in successors
                ],
                "mean_rank_score_when_seen": round(float(np.mean(scores)), 3),
                "low_score_fraction": round(float(np.mean(np.asarray(scores) <= 0.25)), 3),
                "high_score_fraction": round(float(np.mean(np.asarray(scores) >= 0.75)), 3),
                "mean_relative_step_index": round(float(np.mean(item["positions"])), 3),
            }
        )

    rows.sort(
        key=lambda r: (
            -r["reward_bin_counts"].get("very_low", 0),
            -r["normalized_reward_stats"]["very_low_fraction"],
            -r["low_score_fraction"],
            -r["visits"],
            r["anon_state"],
            r["action_code"],
        )
    )

    return {
        "summary_type": "anonymous_empirical_mdp",
        "environment_identity_hidden": True,
        "state_action_semantics_hidden": True,
        "exact_rewards_hidden": True,
        "total_number_of_states_hidden": True,
        "note_on_state_counts": (
            "State counts are counts of anonymous states observed in this recent "
            "trajectory window, not the total number of environment states."
        ),
        "normalized_reward_scale": (
            "Per-step rewards are min-max normalized within this recent window: "
            "0.0 is the worst observed reward and 1.0 is the best observed reward. "
            "Exact raw reward values remain hidden."
        ),
        "score_is_rank_normalized": True,
        "num_episodes": len(episodes),
        "mean_episode_length": round(float(np.mean(lengths)), 1) if lengths else 0.0,
        "min_episode_length": int(np.min(lengths)) if lengths else 0,
        "max_episode_length": int(np.max(lengths)) if lengths else 0,
        "unique_anonymous_states_observed_in_recent_window": len(state_visits),
        "unique_anonymous_actions_observed_in_recent_window": len(action_visits),
        "global_normalized_reward_stats": {
            "mean": round(float(np.mean(norm_rewards)), 3) if norm_rewards else 0.5,
            "very_low_fraction": round(
                float(np.mean(np.asarray(norm_rewards) <= 0.05)), 3
            ) if norm_rewards else 0.0,
            "unique_raw_reward_count_hidden_scale": int(
                len(np.unique(np.round(np.asarray(all_rewards, dtype=float), 8)))
            ) if all_rewards else 0,
        },
        "rank_score_mean": round(float(np.mean(score_by_ep)), 3) if score_by_ep else 0.5,
        "state_visit_counts_top": [
            {"anon_state": s, "count": int(c)}
            for s, c in sorted(state_visits.items(), key=lambda x: (-x[1], x[0]))[:20]
        ],
        "action_visit_counts": dict(sorted(action_visits.items())),
        "state_action_evidence": rows[:max_pairs],
    }
