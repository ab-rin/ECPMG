"""
ecmpg_ppo_prior_runner.py

PPO with optional blinded local policy priors.

Modes:
  none  – standard PPO with the same epsilon/intrinsic schedules.
  kl    – LLM/heuristic local advice becomes a KL prior over actions.
  mask  – LLM/heuristic local advice becomes explicit avoid/prefer/explore losses.
"""

import json
import os
import random
from collections import defaultdict

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from agent.policy.blind_mdp_summary import build_empirical_mdp_summary
from agent.policy.blinder import TabularProPSBlinder
from agent.policy.llm_local_policy_prior import LLMLocalPolicyPrior
from agent.policy.modular_policy_gradient import ModularPolicyPPO


class DiscretizeBoxObservation(gym.ObservationWrapper):
    """
    Convert a finite Box observation into a single discrete state id.
    Used for lightweight tabular experiments on environments like MountainCar.
    """

    def __init__(self, env, bins, low=None, high=None):
        super().__init__(env)
        self.bins = np.asarray(bins, dtype=np.int64)
        if len(self.bins) != int(np.prod(env.observation_space.shape)):
            raise ValueError(
                f"Expected {np.prod(env.observation_space.shape)} bin counts, got {bins}"
            )
        self.low = (
            np.asarray(low, dtype=float).reshape(-1)
            if low is not None
            else env.observation_space.low.reshape(-1).astype(float)
        )
        self.high = (
            np.asarray(high, dtype=float).reshape(-1)
            if high is not None
            else env.observation_space.high.reshape(-1).astype(float)
        )
        if len(self.low) != len(self.bins) or len(self.high) != len(self.bins):
            raise ValueError("Discretization bounds must match observation dimensions.")
        if not np.all(np.isfinite(self.low)) or not np.all(np.isfinite(self.high)):
            raise ValueError("DiscretizeBoxObservation requires finite Box bounds.")
        self.observation_space = gym.spaces.Discrete(int(np.prod(self.bins)))

    def observation(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        ratios = (obs - self.low) / np.maximum(self.high - self.low, 1e-8)
        idxs = np.floor(np.clip(ratios, 0.0, 0.999999) * self.bins).astype(int)
        state_id = 0
        multiplier = 1
        for idx, n_bins in zip(reversed(idxs), reversed(self.bins)):
            state_id += int(idx) * multiplier
            multiplier *= int(n_bins)
        return int(state_id)


def _compute_gae(rewards_train, values_t, values_next, terminated, gamma, gae_lambda):
    advantages = np.zeros(len(rewards_train), dtype=np.float32)
    gae = 0.0
    for t in reversed(range(len(rewards_train))):
        non_term = 1.0 - float(terminated[t])
        delta = rewards_train[t] + gamma * values_next[t] * non_term - values_t[t]
        gae = delta + gamma * gae_lambda * non_term * gae
        advantages[t] = gae
    return advantages, advantages + values_t


def _empirical_progress_potential(episodes, episode_returns, n_states):
    by_state = [[] for _ in range(n_states)]
    if not episodes:
        return np.full(n_states, 0.5, dtype=np.float32)
    returns = np.asarray(episode_returns[-len(episodes):], dtype=np.float32)
    if len(returns) == 0:
        return np.full(n_states, 0.5, dtype=np.float32)
    if float(returns.max() - returns.min()) < 1e-8:
        score_by_ep = np.full(len(returns), 0.5, dtype=np.float32)
    else:
        score_by_ep = (returns - returns.min()) / (returns.max() - returns.min())
    for ep_idx, ep in enumerate(episodes):
        denom = max(1, len(ep) - 1)
        ep_score = float(score_by_ep[min(ep_idx, len(score_by_ep) - 1)])
        for t, (s, _a, _r, ns) in enumerate(ep):
            progress = t / denom
            by_state[int(s)].append(0.35 * ep_score + 0.65 * progress)
            by_state[int(ns)].append(0.35 * ep_score + 0.65 * min(1.0, (t + 1) / denom))
    phi = np.full(n_states, 0.5, dtype=np.float32)
    for s, vals in enumerate(by_state):
        if vals:
            phi[s] = float(np.clip(np.mean(vals), 0.0, 1.0))
    return phi


def _window_stats(values, width):
    vals = [float(x) for x in values[-width:]]
    if not vals:
        return {"count": 0}
    return {
        "count": len(vals),
        "mean": round(float(np.mean(vals)), 4),
        "std": round(float(np.std(vals)), 4),
        "min": round(float(np.min(vals)), 4),
        "max": round(float(np.max(vals)), 4),
    }


def _augment_summary_for_rich_llm(
    summary,
    recent_eps,
    recent_returns,
    potential_phi,
    n_actions,
    update_idx,
    num_updates,
    epsilon_t,
    entropy_coef_t,
    intrinsic_beta_t,
    shaping_beta_t,
):
    rich = dict(summary)
    returns = [float(x) for x in recent_returns]
    lengths = [len(ep) for ep in recent_eps]
    half = max(1, len(returns) // 2)
    prev = returns[-2 * half : -half] if len(returns) >= 2 * half else []
    curr = returns[-half:] if returns else []
    all_actions = [int(a) for ep in recent_eps for _s, a, _r, _ns in ep]
    action_counts = {str(a): 0 for a in range(n_actions)}
    for a in all_actions:
        action_counts[str(a)] = action_counts.get(str(a), 0) + 1
    total_actions = max(1, sum(action_counts.values()))
    action_probs = np.asarray(
        [action_counts.get(str(a), 0) / total_actions for a in range(n_actions)],
        dtype=float,
    )
    action_entropy = float(
        -np.sum(action_probs[action_probs > 0] * np.log(action_probs[action_probs > 0]))
    )
    transition_successors = []
    for row in summary.get("state_action_evidence", []):
        counts = [int(x.get("count", 0)) for x in row.get("successor_counts", [])]
        if counts:
            total = sum(counts)
            transition_successors.append(
                {
                    "anon_state": row.get("anon_state"),
                    "action_code": row.get("action_code"),
                    "visits": row.get("visits"),
                    "successor_count": len(counts),
                    "top_successor_fraction": round(max(counts) / max(1, total), 3),
                }
            )
    phi = np.asarray(potential_phi, dtype=float)
    rich["additional_blinded_training_context"] = {
        "environment_name_hidden": True,
        "raw_episode_returns_visible_but_environment_identity_hidden": True,
        "update_index": int(update_idx),
        "total_updates": int(num_updates),
        "progress_fraction": round(update_idx / max(1, num_updates - 1), 4),
        "return_stats_recent_10": _window_stats(returns, 10),
        "return_stats_recent_50": _window_stats(returns, 50),
        "return_stats_recent_all": _window_stats(returns, len(returns)),
        "return_trend_previous_half_mean": round(float(np.mean(prev)), 4) if prev else None,
        "return_trend_current_half_mean": round(float(np.mean(curr)), 4) if curr else None,
        "episode_length_stats_recent_50": _window_stats(lengths, 50),
        "current_optimizer_controls_before_llm": {
            "epsilon": round(float(epsilon_t), 5),
            "entropy_coef": round(float(entropy_coef_t), 5),
            "intrinsic_beta": round(float(intrinsic_beta_t), 5),
            "shaping_beta": round(float(shaping_beta_t), 5),
        },
        "recent_action_distribution": {
            "counts": action_counts,
            "probabilities": {
                str(a): round(float(action_probs[a]), 4) for a in range(n_actions)
            },
            "entropy": round(action_entropy, 4),
            "max_entropy_for_action_count": round(float(np.log(max(1, n_actions))), 4),
        },
        "empirical_potential_stats": {
            "mean": round(float(np.mean(phi)), 4),
            "std": round(float(np.std(phi)), 4),
            "min": round(float(np.min(phi)), 4),
            "max": round(float(np.max(phi)), 4),
        },
        "transition_stochasticity_top_pairs": transition_successors[:20],
    }
    return rich


def collect_rollout(
    env,
    policy,
    visit_counts,
    episodes_per_update,
    max_steps,
    epsilon_t,
    intrinsic_beta,
    gamma,
    gae_lambda,
    potential_phi=None,
    shaping_beta_t=0.0,
):
    buf = defaultdict(list)
    episode_returns_env = []
    episode_lengths = []
    episodes_for_llm = []

    for _ in range(episodes_per_update):
        state, _ = env.reset()
        ep_s, ep_a, ep_lp, ep_v = [], [], [], []
        ep_r_env, ep_r_train, ep_ns, ep_term = [], [], [], []
        ep_for_llm = []
        ep_return = 0.0

        for _ in range(max_steps):
            state_t = torch.tensor([state], dtype=torch.long)
            with torch.no_grad():
                logits, _, _, value_t = policy(state_t)

            if np.random.random() < epsilon_t:
                action = env.action_space.sample()
            else:
                action = Categorical(logits=logits[0]).sample().item()

            lp_old = Categorical(logits=logits[0]).log_prob(torch.tensor(action)).item()
            r_int = float(intrinsic_beta / np.sqrt(visit_counts[state] + 1))
            visit_counts[state] += 1

            next_state, reward_env, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            shaping = 0.0
            if potential_phi is not None and shaping_beta_t != 0.0:
                shaping = gamma * float(potential_phi[int(next_state)]) - float(
                    potential_phi[int(state)]
                )

            ep_s.append(int(state))
            ep_a.append(int(action))
            ep_lp.append(float(lp_old))
            ep_v.append(float(value_t[0].item()))
            ep_r_env.append(float(reward_env))
            ep_r_train.append(float(reward_env) + r_int + shaping_beta_t * shaping)
            ep_ns.append(int(next_state))
            ep_term.append(bool(terminated))
            ep_for_llm.append((int(state), int(action), float(reward_env), int(next_state)))
            ep_return += float(reward_env)
            state = next_state
            if done:
                break

        v_next = []
        for i, ns in enumerate(ep_ns):
            if ep_term[i]:
                v_next.append(0.0)
            elif i + 1 < len(ep_v):
                v_next.append(ep_v[i + 1])
            else:
                ns_t = torch.tensor([ns], dtype=torch.long)
                with torch.no_grad():
                    _, _, _, ns_val = policy(ns_t)
                v_next.append(float(ns_val[0].item()))

        adv, ret = _compute_gae(
            np.asarray(ep_r_train, dtype=np.float32),
            np.asarray(ep_v, dtype=np.float32),
            np.asarray(v_next, dtype=np.float32),
            np.asarray(ep_term, dtype=bool),
            gamma,
            gae_lambda,
        )

        buf["states"].extend(ep_s)
        buf["actions"].extend(ep_a)
        buf["log_probs_old"].extend(ep_lp)
        buf["advantages"].extend(adv.tolist())
        buf["returns"].extend(ret.tolist())
        buf["rewards_env"].extend(ep_r_env)
        buf["next_states"].extend(ep_ns)

        episode_returns_env.append(ep_return)
        episode_lengths.append(len(ep_s))
        episodes_for_llm.append(ep_for_llm)

    adv_arr = np.asarray(buf["advantages"], dtype=np.float32)
    if adv_arr.std() > 1e-8:
        adv_arr = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)

    rollout_data = {
        "states": np.asarray(buf["states"], dtype=np.int64),
        "actions": np.asarray(buf["actions"], dtype=np.int64),
        "log_probs_old": np.asarray(buf["log_probs_old"], dtype=np.float32),
        "advantages": adv_arr,
        "returns": np.asarray(buf["returns"], dtype=np.float32),
        "rewards_env": np.asarray(buf["rewards_env"], dtype=np.float32),
        "next_states": np.asarray(buf["next_states"], dtype=np.int64),
    }
    return rollout_data, episode_returns_env, episode_lengths, episodes_for_llm


def _empty_prior_tables(n_states, n_actions):
    return {
        "avoid": np.zeros((n_states, n_actions), dtype=np.float32),
        "prefer": np.zeros((n_states, n_actions), dtype=np.float32),
        "explore": np.zeros((n_states, n_actions), dtype=np.float32),
        "kl_mask": np.zeros(n_states, dtype=np.float32),
        "kl_weight": np.zeros(n_states, dtype=np.float32),
        "prior_probs": np.full((n_states, n_actions), 1.0 / n_actions, dtype=np.float32),
    }


def build_prior_tables(
    prior,
    blinder,
    n_states,
    n_actions,
    prior_logit_scale,
    summary=None,
    kl_min_confidence=0.0,
    kl_top_states=0,
    kl_include_explore=True,
    kl_avoid_scale=1.0,
    kl_prefer_scale=1.0,
    kl_explore_scale=0.5,
    kl_evidence_filter=False,
    kl_min_visits=3,
    kl_avoid_min_bad_fraction=0.05,
    kl_avoid_min_low_score_fraction=0.45,
    kl_prefer_min_high_score_fraction=0.45,
    kl_prefer_max_bad_fraction=0.05,
):
    tables = _empty_prior_tables(n_states, n_actions)
    logits = np.zeros((n_states, n_actions), dtype=np.float32)
    state_conf = np.zeros(n_states, dtype=np.float32)
    evidence = {}
    if summary:
        for row in summary.get("state_action_evidence", []):
            evidence[(row.get("anon_state"), int(row.get("action_code", 0)))] = row

    def evidence_allows(kind, state_token, action_code):
        if not kl_evidence_filter:
            return True
        row = evidence.get((state_token, int(action_code)))
        if not row or int(row.get("visits", 0)) < kl_min_visits:
            return False
        bad_frac = float(
            row.get("normalized_reward_stats", {}).get("very_low_fraction", 0.0)
        )
        low_score_frac = float(row.get("low_score_fraction", 0.0))
        high_score_frac = float(row.get("high_score_fraction", 0.0))
        if kind == "avoid":
            return (
                bad_frac >= kl_avoid_min_bad_fraction
                or low_score_frac >= kl_avoid_min_low_score_fraction
            )
        if kind == "prefer":
            return (
                high_score_frac >= kl_prefer_min_high_score_fraction
                and bad_frac <= kl_prefer_max_bad_fraction
            )
        return True

    def decode(state_token, action_code):
        s = int(blinder.real_state_from_token(state_token))
        a = int(blinder.real_action_from_code(action_code))
        if 0 <= s < n_states and 0 <= a < n_actions:
            return s, a
        return None

    for item in prior.get("avoid", []):
        state_token = item.get("state", "")
        action_code = item.get("action", 0)
        if not evidence_allows("avoid", state_token, action_code):
            continue
        decoded = decode(state_token, action_code)
        if decoded is None:
            continue
        s, a = decoded
        conf = float(item.get("confidence", 0.0))
        if conf < kl_min_confidence:
            continue
        tables["avoid"][s, a] = max(tables["avoid"][s, a], conf)
        logits[s, a] -= prior_logit_scale * kl_avoid_scale * conf
        tables["kl_mask"][s] = 1.0
        state_conf[s] = max(state_conf[s], conf)

    for item in prior.get("prefer", []):
        state_token = item.get("state", "")
        action_code = item.get("action", 0)
        if not evidence_allows("prefer", state_token, action_code):
            continue
        decoded = decode(state_token, action_code)
        if decoded is None:
            continue
        s, a = decoded
        conf = float(item.get("confidence", 0.0))
        if conf < kl_min_confidence:
            continue
        tables["prefer"][s, a] = max(tables["prefer"][s, a], conf)
        logits[s, a] += prior_logit_scale * kl_prefer_scale * conf
        tables["kl_mask"][s] = 1.0
        state_conf[s] = max(state_conf[s], conf)

    if kl_include_explore:
        for item in prior.get("explore", []):
            state = item.get("state", "")
            conf = float(item.get("confidence", 0.0))
            if conf < kl_min_confidence:
                continue
            for action_code in item.get("actions", []):
                decoded = decode(state, action_code)
                if decoded is None:
                    continue
                s, a = decoded
                tables["explore"][s, a] = max(tables["explore"][s, a], conf)
                logits[s, a] += prior_logit_scale * kl_explore_scale * conf
                tables["kl_mask"][s] = 1.0
                state_conf[s] = max(state_conf[s], conf)

    if kl_top_states and kl_top_states > 0:
        active = np.flatnonzero(tables["kl_mask"] > 0)
        if len(active) > kl_top_states:
            keep = active[np.argsort(state_conf[active])[-kl_top_states:]]
            keep_mask = np.zeros(n_states, dtype=np.float32)
            keep_mask[keep] = 1.0
            tables["kl_mask"] *= keep_mask
            state_conf *= keep_mask
            logits[tables["kl_mask"] <= 0] = 0.0

    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-8)
    tables["prior_probs"] = probs.astype(np.float32)
    tables["kl_weight"] = (tables["kl_mask"] * np.maximum(state_conf, 1e-6)).astype(
        np.float32
    )
    return tables


def ppo_update(
    policy,
    optimizer,
    rollout_data,
    prior_tables,
    prior_mode,
    ppo_clip,
    ppo_epochs,
    minibatch_size,
    value_coef,
    entropy_coef_t,
    prior_coef_t,
    mask_prefer_coef,
    mask_explore_coef,
    max_grad_norm,
):
    states_t = torch.tensor(rollout_data["states"], dtype=torch.long)
    actions_t = torch.tensor(rollout_data["actions"], dtype=torch.long)
    lp_old_t = torch.tensor(rollout_data["log_probs_old"], dtype=torch.float32)
    adv_t = torch.tensor(rollout_data["advantages"], dtype=torch.float32)
    ret_t = torch.tensor(rollout_data["returns"], dtype=torch.float32)

    prior_probs_t = torch.tensor(prior_tables["prior_probs"], dtype=torch.float32)
    kl_mask_t = torch.tensor(prior_tables["kl_mask"], dtype=torch.float32)
    kl_weight_t = torch.tensor(prior_tables["kl_weight"], dtype=torch.float32)
    avoid_t = torch.tensor(prior_tables["avoid"], dtype=torch.float32)
    prefer_t = torch.tensor(prior_tables["prefer"], dtype=torch.float32)
    explore_t = torch.tensor(prior_tables["explore"], dtype=torch.float32)

    loss_accum = defaultdict(float)
    n_mb = 0
    N = len(states_t)

    for _ in range(ppo_epochs):
        idx = torch.randperm(N)
        for start in range(0, N, minibatch_size):
            mb = idx[start : start + minibatch_size]
            if len(mb) < 2:
                continue

            mb_s = states_t[mb]
            mb_a = actions_t[mb]
            mb_lp = lp_old_t[mb]
            mb_adv = adv_t[mb]
            mb_ret = ret_t[mb]

            logits, _, _, values = policy(mb_s)
            dist = Categorical(logits=logits)
            lp_new = dist.log_prob(mb_a)

            ratio = torch.exp(lp_new - mb_lp)
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1 - ppo_clip, 1 + ppo_clip) * mb_adv
            pol_loss = -torch.min(surr1, surr2).mean()
            val_loss = F.mse_loss(values, mb_ret)
            entropy = dist.entropy().mean()
            L_PPO = pol_loss + value_coef * val_loss - entropy_coef_t * entropy

            L_prior = torch.tensor(0.0)
            L_kl = torch.tensor(0.0)
            L_mask = torch.tensor(0.0)
            L_explore = torch.tensor(0.0)

            probs = torch.softmax(logits, dim=-1)
            log_probs = torch.log_softmax(logits, dim=-1)

            if prior_mode == "kl":
                prior_probs = prior_probs_t[mb_s].clamp_min(1e-8)
                mask = kl_mask_t[mb_s]
                weights = kl_weight_t[mb_s]
                per_state_kl = (probs * (log_probs - torch.log(prior_probs))).sum(dim=-1)
                if weights.sum() > 0:
                    L_kl = (per_state_kl * weights).sum() / weights.sum()
                    L_prior = L_kl
                elif mask.sum() > 0:
                    L_kl = (per_state_kl * mask).sum() / mask.sum()
                    L_prior = L_kl

            elif prior_mode in {"mask", "targeted"}:
                avoid = avoid_t[mb_s]
                prefer = prefer_t[mb_s]
                explore = explore_t[mb_s]
                if prior_mode == "targeted":
                    weights = avoid + prefer
                    targets = prefer.clamp(0.0, 1.0)
                    bce = F.binary_cross_entropy_with_logits(
                        logits, targets, reduction="none"
                    )
                    active = (weights.sum(dim=-1) > 0).float()
                    if active.sum() > 0:
                        per_state = (bce * weights).sum(dim=-1) / weights.sum(
                            dim=-1
                        ).clamp_min(1.0)
                        L_mask = (per_state * active).sum() / active.sum()
                        L_prior = L_mask
                else:
                    avoid_loss = (avoid * probs).sum(dim=-1).mean()
                    prefer_loss = -(prefer * log_probs).sum(dim=-1).mean()
                    explore_weight = explore.max(dim=-1).values.detach()
                    if explore_weight.sum() > 0:
                        L_explore = -(
                            dist.entropy() * explore_weight
                        ).sum() / explore_weight.sum()
                    L_mask = avoid_loss + mask_prefer_coef * prefer_loss
                    L_prior = L_mask + mask_explore_coef * L_explore

            L_total = L_PPO + prior_coef_t * L_prior

            optimizer.zero_grad()
            L_total.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=max_grad_norm)
            optimizer.step()

            loss_accum["policy_loss"] += pol_loss.item()
            loss_accum["value_loss"] += val_loss.item()
            loss_accum["entropy"] += entropy.item()
            loss_accum["L_kl_prior"] += L_kl.item()
            loss_accum["L_mask_prior"] += L_mask.item()
            loss_accum["L_explore_prior"] += L_explore.item()
            loss_accum["L_total"] += L_total.item()
            n_mb += 1

    n_mb = max(1, n_mb)
    return {k: v / n_mb for k, v in loss_accum.items()}


def run_training_loop(
    task: str,
    gym_env_name: str,
    logdir: str,
    num_updates: int = 400,
    episodes_per_update: int = 32,
    max_steps: int = 200,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    lr: float = 0.0003,
    hidden_dim: int = 64,
    ppo_clip: float = 0.2,
    clip_epsilon: float = None,
    ppo_epochs: int = 4,
    minibatch_size: int = 64,
    value_coef: float = 0.5,
    vf_coef: float = None,
    entropy_coef: float = 0.03,
    entropy_coef_final: float = 0.005,
    intrinsic_beta: float = 0.15,
    epsilon_rollout: float = 0.07,
    epsilon_rollout_final: float = 0.01,
    prior_mode: str = "none",
    llm_application: str = None,
    prior_source: str = "llm",
    prior_coef: float = 0.05,
    prior_coef_final: float = 0.01,
    beta_decay_fraction: float = 1.0,
    prior_logit_scale: float = 2.0,
    kl_min_confidence: float = 0.0,
    kl_top_states: int = 0,
    kl_include_explore: bool = True,
    kl_avoid_scale: float = 1.0,
    kl_prefer_scale: float = 1.0,
    kl_explore_scale: float = 0.5,
    kl_evidence_filter: bool = False,
    kl_min_visits: int = 3,
    kl_avoid_min_bad_fraction: float = 0.05,
    kl_avoid_min_low_score_fraction: float = 0.45,
    kl_prefer_min_high_score_fraction: float = 0.45,
    kl_prefer_max_bad_fraction: float = 0.05,
    mask_prefer_coef: float = 0.5,
    mask_explore_coef: float = 0.25,
    llm_interval: int = 20,
    llm_refresh_updates: int = None,
    llm_model_name: str = "deepseek-chat",
    fallback_on_llm_error: bool = True,
    blinder_seed: int = 42,
    reward_binning: bool = True,
    max_recent_multiplier: int = 6,
    max_mdp_pairs: int = 80,
    run_env_guess_audit: bool = True,
    max_grad_norm: float = 0.5,
    gym_env_kwargs: dict = None,
    discretize_obs_bins=None,
    discretize_obs_low=None,
    discretize_obs_high=None,
    shaping_beta_start: float = 0.5,
    shaping_beta_final: float = 0.0,
    shaping_decay_fraction: float = 0.5,
    scheduler_min_gap: int = 20,
    scheduler_lock_return: float = -75.0,
    scheduler_lock_min_update: int = 250,
    scheduler_lock_window: int = 10,
    scheduler_lock_epsilon_multiplier: float = 0.5,
    scheduler_lock_entropy_multiplier: float = 0.5,
    scheduler_lock_intrinsic_beta_multiplier: float = 0.5,
    phase_eval_gap: int = 20,
    phase_window: int = 10,
    phase_plateau_delta: float = 1.0,
    phase_boost_updates: int = 40,
    phase_boost_epsilon_multiplier: float = 1.35,
    phase_boost_entropy_multiplier: float = 1.25,
    phase_boost_intrinsic_beta_multiplier: float = 1.25,
    phase_boost_shaping_multiplier: float = 1.10,
    phase_stabilize_epsilon_multiplier: float = 0.85,
    phase_stabilize_entropy_multiplier: float = 0.85,
    phase_stabilize_intrinsic_beta_multiplier: float = 0.90,
    phase_stabilize_shaping_multiplier: float = 0.90,
    llm_phase_blend: float = 0.60,
    llm_aux_smooth: float = 0.50,
    seed: int = 0,
    **kwargs,
):
    assert task == "ecmpg_ppo_prior_blinded", f"Unexpected task: {task}"
    if clip_epsilon is not None:
        ppo_clip = clip_epsilon
    if vf_coef is not None:
        value_coef = vf_coef

    if llm_application:
        app_to_mode = {
            "none": "none",
            "local_kl": "kl",
            "verified_kl": "kl",
            "targeted_loss": "targeted",
            "potential_shaping": "none",
            "targeted_potential": "targeted",
            "empirical_potential": "none",
            "failure_scheduler": "none",
            "failure_scheduler_locked": "none",
            "aux_weights_locked": "none",
            "phase_controller": "none",
            "llm_phase_controller": "none",
            "llm_lock_guard": "none",
            "llm_lock_guard_veto": "none",
            "rich_aux_locked": "none",
            "rich_aux_open": "none",
            "rich_aux_open_exploit": "none",
            "rich_aux_aggressive": "none",
            "scripted_exploit_decay": "none",
            "scripted_exploit_fast": "none",
            "scripted_exploit_soft": "none",
            "scripted_exploit_recovery": "none",
        }
        prior_mode = app_to_mode.get(llm_application, prior_mode)
    if llm_refresh_updates is not None:
        llm_interval = llm_refresh_updates
    prior_mode = prior_mode.lower()
    assert prior_mode in {"none", "kl", "mask", "targeted"}, f"Unknown prior_mode: {prior_mode}"
    os.makedirs(logdir, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make(gym_env_name, **(gym_env_kwargs or {}))
    if discretize_obs_bins is not None:
        env = DiscretizeBoxObservation(
            env,
            discretize_obs_bins,
            low=discretize_obs_low,
            high=discretize_obs_high,
        )
    env.reset(seed=seed)
    env.action_space.seed(seed)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    print(
        f"\nPPO Local Prior | mode={prior_mode} source={prior_source} | "
        f"{gym_env_name} | states={n_states} actions={n_actions}"
    )

    blinder = TabularProPSBlinder(
        states=list(range(n_states)),
        actions=list(range(n_actions)),
        seed=blinder_seed,
        reward_binning=reward_binning,
    )
    policy = ModularPolicyPPO(n_states=n_states, n_actions=n_actions, hidden_dim=hidden_dim)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    prior_client = LLMLocalPolicyPrior(
        model_name=llm_model_name,
        mode=(
            "none"
            if (
                prior_mode == "none"
                and llm_application
                not in {
                    "potential_shaping",
                    "targeted_potential",
                    "failure_scheduler",
                    "failure_scheduler_locked",
                    "aux_weights_locked",
                    "phase_controller",
                    "llm_phase_controller",
                    "llm_lock_guard",
                    "llm_lock_guard_veto",
                    "rich_aux_locked",
                    "rich_aux_open",
                    "rich_aux_open_exploit",
                    "rich_aux_aggressive",
                    "scripted_exploit_decay",
                    "scripted_exploit_fast",
                    "scripted_exploit_soft",
                    "scripted_exploit_recovery",
                }
            )
            else prior_source
        ),
        fallback_on_error=fallback_on_llm_error,
    )
    prior = {"avoid": [], "prefer": [], "explore": [], "evidence": ["initial empty prior"]}
    prior_tables = _empty_prior_tables(n_states, n_actions)
    potential_phi = np.full(n_states, 0.5, dtype=np.float32)
    schedule = {
        "epsilon_multiplier": 1.0,
        "entropy_multiplier": 1.0,
        "intrinsic_beta_multiplier": 1.0,
        "risk_mode": "medium",
    }
    schedule_until = -1
    scheduler_locked = False
    aux_weights = {
        "epsilon_multiplier": 1.0,
        "entropy_multiplier": 1.0,
        "intrinsic_beta_multiplier": 1.0,
        "shaping_beta_multiplier": 1.0,
    }
    aux_until = -1

    visit_counts = np.zeros(n_states, dtype=np.int64)
    all_returns_env = []
    recent_eps = []
    recent_returns = []
    max_recent = max_recent_multiplier * episodes_per_update
    diagnostics = []
    prior_history = []
    final_summary = None

    for update_idx in range(num_updates):
        progress = update_idx / max(1, num_updates - 1)
        epsilon_t = epsilon_rollout + progress * (epsilon_rollout_final - epsilon_rollout)
        entropy_coef_t = entropy_coef + progress * (entropy_coef_final - entropy_coef)
        beta_progress = min(1.0, progress / max(beta_decay_fraction, 1e-8))
        prior_coef_t = prior_coef + beta_progress * (prior_coef_final - prior_coef)
        if prior_mode == "none":
            prior_coef_t = 0.0
        shaping_progress = min(1.0, progress / max(shaping_decay_fraction, 1e-8))
        shaping_beta_t = shaping_beta_start + shaping_progress * (
            shaping_beta_final - shaping_beta_start
        )
        if llm_application not in {
            "potential_shaping",
            "targeted_potential",
            "empirical_potential",
            "aux_weights_locked",
            "phase_controller",
            "llm_phase_controller",
            "llm_lock_guard",
            "llm_lock_guard_veto",
            "rich_aux_locked",
            "rich_aux_open",
            "rich_aux_open_exploit",
            "rich_aux_aggressive",
            "scripted_exploit_decay",
            "scripted_exploit_fast",
            "scripted_exploit_soft",
            "scripted_exploit_recovery",
        }:
            shaping_beta_t = 0.0
        if (
            llm_application
            in {
                "aux_weights_locked",
                "phase_controller",
                "llm_phase_controller",
                "llm_lock_guard",
                "llm_lock_guard_veto",
                "rich_aux_locked",
                "rich_aux_open",
                "rich_aux_open_exploit",
                "rich_aux_aggressive",
                "scripted_exploit_decay",
                "scripted_exploit_fast",
                "scripted_exploit_soft",
                "scripted_exploit_recovery",
            }
            and update_idx <= aux_until
        ):
            epsilon_t *= aux_weights["epsilon_multiplier"]
            entropy_coef_t *= aux_weights["entropy_multiplier"]
            intrinsic_beta_t = intrinsic_beta * aux_weights["intrinsic_beta_multiplier"]
            shaping_beta_t *= aux_weights["shaping_beta_multiplier"]
        else:
            intrinsic_beta_t = intrinsic_beta
        if (
            llm_application in {"failure_scheduler", "failure_scheduler_locked"}
            and update_idx <= schedule_until
        ):
            epsilon_t *= schedule["epsilon_multiplier"]
            entropy_coef_t *= schedule["entropy_multiplier"]
            intrinsic_beta_t = intrinsic_beta * schedule["intrinsic_beta_multiplier"]

        rollout_data, ep_returns, ep_lengths, eps_for_llm = collect_rollout(
            env,
            policy,
            visit_counts,
            episodes_per_update,
            max_steps,
            epsilon_t,
            intrinsic_beta_t,
            gamma,
            gae_lambda,
            potential_phi=potential_phi,
            shaping_beta_t=shaping_beta_t,
        )
        all_returns_env.extend(ep_returns)
        recent_eps.extend(eps_for_llm)
        recent_returns.extend(ep_returns)
        if len(recent_eps) > max_recent:
            recent_eps = recent_eps[-max_recent:]
            recent_returns = recent_returns[-max_recent:]

        if (
            llm_application == "failure_scheduler_locked"
            and not scheduler_locked
            and update_idx >= scheduler_lock_min_update
        ):
            lock_vals = recent_returns[-scheduler_lock_window:]
            if lock_vals and float(np.mean(lock_vals)) >= scheduler_lock_return:
                scheduler_locked = True
                schedule = {
                    "epsilon_multiplier": scheduler_lock_epsilon_multiplier,
                    "entropy_multiplier": scheduler_lock_entropy_multiplier,
                    "intrinsic_beta_multiplier": scheduler_lock_intrinsic_beta_multiplier,
                    "risk_mode": "locked_exploit",
                }
                schedule_until = num_updates + 1
                prior_history.append(
                    {
                        "update": update_idx,
                        "schedule": {
                            "failure_mode": "locked_exploit",
                            "schedule": schedule,
                            "duration_updates": num_updates - update_idx,
                        },
                    }
                )
                print(
                    f"  [schedule-lock @{update_idx:4d}] "
                    f"mean={np.mean(lock_vals):.1f} {schedule}"
                )

        do_regular_llm = update_idx > 0 and update_idx % llm_interval == 0
        if (
            llm_application
            in {
                "aux_weights_locked",
                "phase_controller",
                "llm_lock_guard",
                "llm_lock_guard_veto",
                "rich_aux_locked",
                "rich_aux_aggressive",
            }
            and not scheduler_locked
            and update_idx >= scheduler_lock_min_update
        ):
            lock_vals = recent_returns[-scheduler_lock_window:]
            if lock_vals and float(np.mean(lock_vals)) >= scheduler_lock_return:
                if llm_application in {"llm_lock_guard", "llm_lock_guard_veto"}:
                    final_summary = build_empirical_mdp_summary(
                        recent_eps,
                        blinder,
                        recent_returns[-len(recent_eps):],
                        max_pairs=max_mdp_pairs,
                    )
                    final_summary = _augment_summary_for_rich_llm(
                        final_summary,
                        recent_eps,
                        recent_returns,
                        potential_phi,
                        n_actions,
                        update_idx,
                        num_updates,
                        epsilon_t,
                        entropy_coef_t,
                        intrinsic_beta_t,
                        shaping_beta_t,
                    )
                    final_summary["candidate_lock_context"] = {
                        "candidate_lock_mean_return": round(float(np.mean(lock_vals)), 4),
                        "candidate_lock_window": int(scheduler_lock_window),
                        "default_lock_weights": {
                            "epsilon_multiplier": scheduler_lock_epsilon_multiplier,
                            "entropy_multiplier": scheduler_lock_entropy_multiplier,
                            "intrinsic_beta_multiplier": scheduler_lock_intrinsic_beta_multiplier,
                            "shaping_beta_multiplier": 0.5,
                        },
                        "controller_instruction": (
                            "Decide whether to permanent-lock, soft-lock, open-exploit "
                            "without permanent lock, defer, or recover exploration."
                        ),
                    }
                    aux = prior_client.get_aux_weights(
                        final_summary,
                        prompt_save_path=f"{logdir}/lock_guard_prompt_{update_idx:04d}.txt",
                        style="lock_guard",
                    )
                    phase = str(aux.get("phase", "defer")).lower()
                    proposed = aux.get("weights", {})
                    default_weights = {
                        "epsilon_multiplier": scheduler_lock_epsilon_multiplier,
                        "entropy_multiplier": scheduler_lock_entropy_multiplier,
                        "intrinsic_beta_multiplier": scheduler_lock_intrinsic_beta_multiplier,
                        "shaping_beta_multiplier": 0.5,
                    }
                    aux_weights = {
                        k: float(proposed.get(k, default_weights[k]))
                        for k in default_weights
                    }
                    if llm_application == "llm_lock_guard_veto":
                        confidence = float(aux.get("confidence", 0.0) or 0.0)
                        veto = (
                            confidence >= 0.85
                            and (
                                "recover" in phase
                                or "defer" in phase
                                or "open_exploit" in phase
                            )
                        )
                        if veto:
                            aux_until = update_idx + int(aux.get("duration_updates", llm_interval))
                        else:
                            scheduler_locked = True
                            aux_weights = dict(default_weights)
                            aux_until = num_updates + 1
                    elif "lock_exploit" in phase and "soft" not in phase:
                        scheduler_locked = True
                        aux_until = num_updates + 1
                    elif "soft_lock" in phase or phase == "exploit":
                        scheduler_locked = True
                        aux_weights = {
                            "epsilon_multiplier": min(aux_weights["epsilon_multiplier"], max(0.55, scheduler_lock_epsilon_multiplier)),
                            "entropy_multiplier": min(aux_weights["entropy_multiplier"], max(0.55, scheduler_lock_entropy_multiplier)),
                            "intrinsic_beta_multiplier": min(aux_weights["intrinsic_beta_multiplier"], max(0.50, scheduler_lock_intrinsic_beta_multiplier)),
                            "shaping_beta_multiplier": min(aux_weights["shaping_beta_multiplier"], 0.70),
                        }
                        aux_until = num_updates + 1
                    else:
                        aux_until = update_idx + int(aux.get("duration_updates", llm_interval))
                    prior_history.append(
                        {
                            "update": update_idx,
                            "llm_lock_guard": phase,
                            "llm_lock_guard_mode": llm_application,
                            "confidence": aux.get("confidence"),
                            "candidate_lock_mean": float(np.mean(lock_vals)),
                            "aux_weights": dict(aux_weights),
                            "scheduler_locked": bool(scheduler_locked),
                        }
                    )
                    print(
                        f"  [llm-lock-guard @{update_idx:4d}] {phase} "
                        f"mean={np.mean(lock_vals):.1f} locked={scheduler_locked} {aux_weights}"
                    )
                else:
                    scheduler_locked = True
                    aux_weights = {
                        "epsilon_multiplier": scheduler_lock_epsilon_multiplier,
                        "entropy_multiplier": scheduler_lock_entropy_multiplier,
                        "intrinsic_beta_multiplier": scheduler_lock_intrinsic_beta_multiplier,
                        "shaping_beta_multiplier": 0.5,
                    }
                    aux_until = num_updates + 1
                    prior_history.append(
                        {
                            "update": update_idx,
                            "aux_weights": dict(aux_weights),
                            "phase": "locked_exploit",
                        }
                    )
                    print(
                        f"  [aux-lock @{update_idx:4d}] "
                        f"mean={np.mean(lock_vals):.1f} {aux_weights}"
                    )

        if (
            llm_application in {"phase_controller", "llm_phase_controller", "llm_lock_guard", "llm_lock_guard_veto"}
            and not scheduler_locked
            and update_idx > 0
            and update_idx % max(1, phase_eval_gap) == 0
            and len(recent_returns) >= 2 * phase_window
        ):
            prev_vals = recent_returns[-2 * phase_window : -phase_window]
            curr_vals = recent_returns[-phase_window:]
            prev_mean = float(np.mean(prev_vals))
            curr_mean = float(np.mean(curr_vals))
            if curr_mean < prev_mean + phase_plateau_delta:
                rule_weights = {
                    "epsilon_multiplier": phase_boost_epsilon_multiplier,
                    "entropy_multiplier": phase_boost_entropy_multiplier,
                    "intrinsic_beta_multiplier": phase_boost_intrinsic_beta_multiplier,
                    "shaping_beta_multiplier": phase_boost_shaping_multiplier,
                }
                phase = "plateau_boost"
            else:
                rule_weights = {
                    "epsilon_multiplier": phase_stabilize_epsilon_multiplier,
                    "entropy_multiplier": phase_stabilize_entropy_multiplier,
                    "intrinsic_beta_multiplier": phase_stabilize_intrinsic_beta_multiplier,
                    "shaping_beta_multiplier": phase_stabilize_shaping_multiplier,
                }
                phase = "stabilize"
            aux_weights = dict(rule_weights)
            event = {
                "update": update_idx,
                "phase_controller": phase,
                "prev_mean": prev_mean,
                "curr_mean": curr_mean,
                "rule_weights": dict(rule_weights),
            }
            duration_updates = phase_boost_updates
            if llm_application == "llm_phase_controller":
                final_summary = build_empirical_mdp_summary(
                    recent_eps,
                    blinder,
                    recent_returns[-len(recent_eps):],
                    max_pairs=max_mdp_pairs,
                )
                aux = prior_client.get_aux_weights(
                    final_summary,
                    prompt_save_path=f"{logdir}/llm_phase_prompt_{update_idx:04d}.txt",
                )
                llm_weights = aux.get("weights", {})
                blend = max(0.0, min(1.0, float(llm_phase_blend)))
                aux_weights = {
                    k: (1.0 - blend) * float(rule_weights.get(k, 1.0))
                    + blend * float(llm_weights.get(k, rule_weights.get(k, 1.0)))
                    for k in rule_weights
                }
                duration_updates = int(aux.get("duration_updates", phase_boost_updates))
                phase = f"{phase}+llm_{aux.get('phase', 'mixed')}"
                event.update(
                    {
                        "llm_phase": aux.get("phase"),
                        "llm_confidence": aux.get("confidence"),
                        "llm_weights": dict(llm_weights),
                        "llm_blend": blend,
                    }
                )
            aux_until = update_idx + duration_updates
            event["phase_controller"] = phase
            event["aux_weights"] = dict(aux_weights)
            event["duration_updates"] = duration_updates
            prior_history.append(event)
            print(
                f"  [phase @{update_idx:4d}] {phase} "
                f"prev={prev_mean:.1f} curr={curr_mean:.1f} {aux_weights}"
            )

        if (
            llm_application
            in {
                "empirical_potential",
                "aux_weights_locked",
                "phase_controller",
                "llm_phase_controller",
                "llm_lock_guard",
                "llm_lock_guard_veto",
                "rich_aux_locked",
                "rich_aux_open",
                "rich_aux_open_exploit",
                "rich_aux_aggressive",
                "scripted_exploit_decay",
                "scripted_exploit_fast",
                "scripted_exploit_soft",
                "scripted_exploit_recovery",
            }
            and do_regular_llm
        ):
            new_phi = _empirical_progress_potential(recent_eps, recent_returns, n_states)
            potential_phi = 0.5 * potential_phi + 0.5 * new_phi
            prior_history.append({"update": update_idx, "empirical_potential": True})
            print(f"  [empirical-potential @{update_idx:4d}]")
        if (
            llm_application
            in {
                "scripted_exploit_decay",
                "scripted_exploit_fast",
                "scripted_exploit_soft",
                "scripted_exploit_recovery",
            }
            and do_regular_llm
            and not scheduler_locked
        ):
            recent_mean = float(np.mean(recent_returns[-max(10, scheduler_lock_window) :]))
            recent_len = float(np.mean([len(ep) for ep in recent_eps[-max(10, scheduler_lock_window) :]]))
            old_weights = dict(aux_weights)
            phase = "stabilize"
            if llm_application == "scripted_exploit_soft":
                exploit = {"epsilon_multiplier": 0.72, "entropy_multiplier": 0.72, "intrinsic_beta_multiplier": 0.75, "shaping_beta_multiplier": 0.65}
                mixed = {"epsilon_multiplier": 0.88, "entropy_multiplier": 0.86, "intrinsic_beta_multiplier": 0.90, "shaping_beta_multiplier": 0.82}
                explore = {"epsilon_multiplier": 1.05, "entropy_multiplier": 1.00, "intrinsic_beta_multiplier": 1.05, "shaping_beta_multiplier": 1.00}
            elif llm_application == "scripted_exploit_fast":
                exploit = {"epsilon_multiplier": 0.42, "entropy_multiplier": 0.42, "intrinsic_beta_multiplier": 0.45, "shaping_beta_multiplier": 0.35}
                mixed = {"epsilon_multiplier": 0.70, "entropy_multiplier": 0.68, "intrinsic_beta_multiplier": 0.74, "shaping_beta_multiplier": 0.60}
                explore = {"epsilon_multiplier": 0.95, "entropy_multiplier": 0.92, "intrinsic_beta_multiplier": 0.98, "shaping_beta_multiplier": 0.90}
            else:
                exploit = {"epsilon_multiplier": 0.55, "entropy_multiplier": 0.52, "intrinsic_beta_multiplier": 0.58, "shaping_beta_multiplier": 0.45}
                mixed = {"epsilon_multiplier": 0.82, "entropy_multiplier": 0.80, "intrinsic_beta_multiplier": 0.85, "shaping_beta_multiplier": 0.75}
                explore = {"epsilon_multiplier": 1.05, "entropy_multiplier": 1.00, "intrinsic_beta_multiplier": 1.05, "shaping_beta_multiplier": 1.00}
            if update_idx < 120 or recent_len > 145:
                target_weights = explore
                phase = "explore"
            elif recent_len <= 118 or recent_mean >= -112.0 or update_idx >= 300:
                target_weights = exploit
                phase = "exploit"
            else:
                target_weights = mixed
                phase = "mixed"
            if llm_application == "scripted_exploit_recovery" and len(recent_returns) >= 40:
                prev = float(np.mean(recent_returns[-40:-20]))
                curr = float(np.mean(recent_returns[-20:]))
                if curr < prev - 4.0:
                    target_weights = mixed
                    phase = "recovery_mixed"
            smooth = 0.50
            if llm_application == "scripted_exploit_fast":
                smooth = 0.25
            elif llm_application == "scripted_exploit_soft":
                smooth = 0.65
            aux_weights = {
                k: smooth * float(old_weights.get(k, 1.0))
                + (1.0 - smooth) * float(target_weights.get(k, 1.0))
                for k in old_weights
            }
            aux_until = update_idx + llm_interval
            prior_history.append(
                {
                    "update": update_idx,
                    "scripted_phase": phase,
                    "recent_mean": recent_mean,
                    "recent_len": recent_len,
                    "aux_weights": dict(aux_weights),
                }
            )
            print(
                f"  [scripted-aux @{update_idx:4d}] {phase} "
                f"mean={recent_mean:.1f} len={recent_len:.1f} {aux_weights}"
            )
        if (
            llm_application
            in {
                "aux_weights_locked",
                "rich_aux_locked",
                "rich_aux_open",
                "rich_aux_open_exploit",
                "rich_aux_aggressive",
            }
            and do_regular_llm
            and not scheduler_locked
        ):
            final_summary = build_empirical_mdp_summary(
                recent_eps,
                blinder,
                recent_returns[-len(recent_eps):],
                max_pairs=max_mdp_pairs,
            )
            style = "standard"
            if llm_application == "rich_aux_locked":
                style = "rich_locked"
            elif llm_application == "rich_aux_open":
                style = "rich_open"
            elif llm_application == "rich_aux_open_exploit":
                style = "rich_open_exploit"
            elif llm_application == "rich_aux_aggressive":
                style = "rich_aggressive"
            if llm_application.startswith("rich_aux_"):
                final_summary = _augment_summary_for_rich_llm(
                    final_summary,
                    recent_eps,
                    recent_returns,
                    potential_phi,
                    n_actions,
                    update_idx,
                    num_updates,
                    epsilon_t,
                    entropy_coef_t,
                    intrinsic_beta_t,
                    shaping_beta_t,
                )
            aux = prior_client.get_aux_weights(
                final_summary,
                prompt_save_path=f"{logdir}/aux_weights_prompt_{update_idx:04d}.txt",
                style=style,
            )
            new_weights = aux.get("weights", aux_weights)
            smooth = max(0.0, min(1.0, float(llm_aux_smooth)))
            if llm_application == "rich_aux_aggressive":
                smooth = min(smooth, 0.2)
            aux_weights = {
                k: smooth * float(aux_weights.get(k, 1.0))
                + (1.0 - smooth) * float(new_weights.get(k, 1.0))
                for k in aux_weights
            }
            aux_until = update_idx + int(aux.get("duration_updates", llm_interval))
            prior_history.append({"update": update_idx, "aux_weights": dict(aux_weights), "phase": aux.get("phase")})
            print(f"  [aux @{update_idx:4d}] {aux.get('phase')} {aux_weights}")
        do_scheduler_llm = (
            llm_application in {"failure_scheduler", "failure_scheduler_locked"}
            and update_idx > 0
            and update_idx % scheduler_min_gap == 0
            and not scheduler_locked
        )
        if (
            prior_mode != "none"
            or llm_application in {"potential_shaping", "targeted_potential"}
        ) and do_regular_llm:
            final_summary = build_empirical_mdp_summary(
                recent_eps,
                blinder,
                recent_returns[-len(recent_eps):],
                max_pairs=max_mdp_pairs,
            )
            prompt_path = f"{logdir}/local_prior_prompt_{update_idx:04d}.txt"
            if llm_application == "potential_shaping":
                potentials = prior_client.get_potentials(final_summary, prompt_save_path=prompt_path)
                for item in potentials.get("potentials", []):
                    try:
                        s = int(blinder.real_state_from_token(item.get("state", "")))
                    except Exception:
                        continue
                    conf = float(item.get("confidence", 0.0))
                    potential_phi[s] = (1.0 - conf) * potential_phi[s] + conf * float(item.get("phi", 0.5))
                prior_history.append({"update": update_idx, "potentials": potentials})
                print(f"  [potentials @{update_idx:4d}] n={len(potentials.get('potentials', []))}")
            else:
                prior = prior_client.get_prior(final_summary, prompt_save_path=prompt_path)
                prior_tables = build_prior_tables(
                    prior,
                    blinder,
                    n_states,
                    n_actions,
                    prior_logit_scale,
                    summary=final_summary,
                    kl_min_confidence=kl_min_confidence,
                    kl_top_states=kl_top_states,
                    kl_include_explore=kl_include_explore,
                    kl_avoid_scale=kl_avoid_scale,
                    kl_prefer_scale=kl_prefer_scale,
                    kl_explore_scale=kl_explore_scale,
                    kl_evidence_filter=kl_evidence_filter,
                    kl_min_visits=kl_min_visits,
                    kl_avoid_min_bad_fraction=kl_avoid_min_bad_fraction,
                    kl_avoid_min_low_score_fraction=kl_avoid_min_low_score_fraction,
                    kl_prefer_min_high_score_fraction=kl_prefer_min_high_score_fraction,
                    kl_prefer_max_bad_fraction=kl_prefer_max_bad_fraction,
                )
                prior_history.append({"update": update_idx, "prior": prior})
                print(
                    f"  [prior @{update_idx:4d}] "
                    f"avoid={len(prior.get('avoid', []))} "
                    f"prefer={len(prior.get('prefer', []))} "
                    f"explore={len(prior.get('explore', []))}"
                )
                if llm_application == "targeted_potential":
                    potentials = prior_client.get_potentials(
                        final_summary,
                        prompt_save_path=f"{logdir}/potential_prompt_{update_idx:04d}.txt",
                    )
                    for item in potentials.get("potentials", []):
                        try:
                            s = int(blinder.real_state_from_token(item.get("state", "")))
                        except Exception:
                            continue
                        conf = float(item.get("confidence", 0.0))
                        potential_phi[s] = (
                            (1.0 - conf) * potential_phi[s]
                            + conf * float(item.get("phi", 0.5))
                        )
                    prior_history.append({"update": update_idx, "potentials": potentials})
                    print(
                        f"  [potentials @{update_idx:4d}] "
                        f"n={len(potentials.get('potentials', []))}"
                    )

        if do_scheduler_llm:
            final_summary = build_empirical_mdp_summary(
                recent_eps,
                blinder,
                recent_returns[-len(recent_eps):],
                max_pairs=max_mdp_pairs,
            )
            sched = prior_client.get_schedule(
                final_summary, prompt_save_path=f"{logdir}/schedule_prompt_{update_idx:04d}.txt"
            )
            schedule = sched.get("schedule", schedule)
            schedule_until = update_idx + int(sched.get("duration_updates", 20))
            prior_history.append({"update": update_idx, "schedule": sched})
            print(f"  [schedule @{update_idx:4d}] {sched.get('failure_mode')} {schedule}")

        loss_dict = ppo_update(
            policy,
            optimizer,
            rollout_data,
            prior_tables,
            prior_mode,
            ppo_clip,
            ppo_epochs,
            minibatch_size,
            value_coef,
            entropy_coef_t,
            prior_coef_t,
            mask_prefer_coef,
            mask_explore_coef,
            max_grad_norm,
        )

        mean_ret = float(np.mean(ep_returns))
        diagnostics.append(
            {
                "update": update_idx,
                "mean_return": mean_ret,
                "mean_ep_len": float(np.mean(ep_lengths)),
                "epsilon": round(epsilon_t, 4),
                "entropy_coef": round(entropy_coef_t, 5),
                "prior_coef": round(prior_coef_t, 6),
                "prior_mode": prior_mode,
                "prior_source": prior_source,
                "prior_counts": {
                    "avoid": len(prior.get("avoid", [])),
                    "prefer": len(prior.get("prefer", [])),
                    "explore": len(prior.get("explore", [])),
                },
                "kl_active_states": int(np.sum(prior_tables["kl_mask"] > 0)),
                "kl_mean_weight": float(np.mean(prior_tables["kl_weight"])),
                **loss_dict,
            }
        )

        if update_idx % 10 == 0:
            print(
                f"  Update {update_idx:4d} | ret={mean_ret:8.1f} | "
                f"len={np.mean(ep_lengths):.0f} | pol={loss_dict['policy_loss']:.4f} | "
                f"val={loss_dict['value_loss']:.4f} | ent={loss_dict['entropy']:.3f} | "
                f"prior={prior_coef_t:.3f}"
            )

    if final_summary is None:
        final_summary = build_empirical_mdp_summary(
            recent_eps,
            blinder,
            recent_returns[-len(recent_eps):],
            max_pairs=max_mdp_pairs,
        )

    guess = None
    if run_env_guess_audit and prior_source == "llm":
        guess = prior_client.guess_environment(final_summary, f"{logdir}/env_guess_audit.json")
        print(f"  [env guess audit] {guess}")

    env.close()
    torch.save(policy.state_dict(), f"{logdir}/policy_final.pt")
    np.save(f"{logdir}/returns.npy", np.asarray(all_returns_env))
    with open(f"{logdir}/diagnostics.json", "w") as fh:
        json.dump(diagnostics, fh, indent=2)
    with open(f"{logdir}/prior_history.json", "w") as fh:
        json.dump(prior_history, fh, indent=2)
    with open(f"{logdir}/final_blind_mdp_summary.json", "w") as fh:
        json.dump(final_summary, fh, indent=2)
    if guess is not None:
        with open(f"{logdir}/env_guess_audit.json", "w") as fh:
            json.dump(guess, fh, indent=2)

    final_mean = float(np.mean(all_returns_env[-10 * episodes_per_update:]))
    print(f"\nTraining complete. Logs -> {logdir}/")
    print(f"Final 10-update mean return: {final_mean:.1f}")
