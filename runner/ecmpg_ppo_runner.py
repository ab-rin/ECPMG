"""
ecmpg_ppo_runner.py  –  Evidence-Calibrated Modular PPO (ECMPG-PPO)

Replaces the REINFORCE training core with PPO + GAE while keeping
the same research idea: the LLM only outputs module weights (lambdas),
never policy parameters or actions.

Key improvements over REINFORCE baseline:
  • PPO clip objective reduces variance vs REINFORCE
  • GAE (λ=0.95) provides better credit assignment across long episodes
  • Scalar value head bootstraps returns (handles 200-step horizon)
  • Count-based intrinsic reward prevents the agent stalling after cliff avoidance
  • Epsilon-greedy rollout ensures minimal exploration even if policy collapses
  • Entropy coefficient and epsilon anneal smoothly so the final policy converges
"""

import os
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import gymnasium as gym

from agent.policy.modular_policy_gradient import ModularPolicyPPO, MODULE_NAMES
from agent.policy.blinder import TabularProPSBlinder
from agent.policy.blind_trajectory_summary import build_blind_summary
from agent.policy.llm_module_weighting import LLMModuleWeighter


# ---------------------------------------------------------------------------
# GAE
# ---------------------------------------------------------------------------

def _compute_gae(
    rewards_train: np.ndarray,
    values_t: np.ndarray,
    values_next: np.ndarray,       # V(s_{t+1}), already 0 where terminated
    terminated: np.ndarray,        # True = terminal, False = in-episode or truncated
    gamma: float,
    gae_lambda: float,
) -> tuple:
    T = len(rewards_train)
    advantages = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        non_terminal = 1.0 - float(terminated[t])
        delta = rewards_train[t] + gamma * values_next[t] * non_terminal - values_t[t]
        gae = delta + gamma * gae_lambda * non_terminal * gae
        advantages[t] = gae
    returns = advantages + values_t
    return advantages, returns


# ---------------------------------------------------------------------------
# Rollout collection
# ---------------------------------------------------------------------------

def collect_rollout(
    env,
    policy: ModularPolicyPPO,
    visit_counts: np.ndarray,
    episodes_per_update: int,
    max_steps: int,
    epsilon_t: float,
    intrinsic_beta: float,
    gamma: float,
    gae_lambda: float,
):
    """
    Collect `episodes_per_update` complete episodes with GAE pre-computed.

    Returns
    -------
    rollout_data : dict of flat np arrays (one row per environment step)
    episode_returns_env : list[float]  – raw env return per episode
    episode_lengths     : list[int]
    episodes_for_llm    : list[list[tuple(s,a,r_env,ns)]]
    """
    # Flat accumulators (filled per-episode after GAE)
    buf_states, buf_actions           = [], []
    buf_lp_old, buf_val_old           = [], []
    buf_r_env, buf_adv, buf_ret       = [], [], []
    buf_next_states                   = []

    episode_returns_env: list = []
    episode_lengths:     list = []
    episodes_for_llm:    list = []

    for _ in range(episodes_per_update):
        state, _ = env.reset()

        ep_s, ep_a, ep_lp, ep_v      = [], [], [], []
        ep_r_env, ep_r_train, ep_ns  = [], [], []
        ep_terminated                 = []
        ep_v_next                     = []
        ep_return_env                 = 0.0
        ep_for_llm                    = []
        done = False

        for _ in range(max_steps):
            if done:
                break

            state_t = torch.tensor([state], dtype=torch.long)
            with torch.no_grad():
                final_logits, _, _, value_t = policy(state_t)

            # ε-greedy action selection
            if np.random.random() < epsilon_t:
                action = env.action_space.sample()
            else:
                action = Categorical(logits=final_logits[0]).sample().item()

            # log_prob under current policy (not ε-greedy mixture — small bias, ok)
            lp_old = Categorical(logits=final_logits[0]).log_prob(
                torch.tensor(action)
            ).item()

            # Count-based intrinsic reward
            r_int = float(intrinsic_beta / np.sqrt(visit_counts[state] + 1))
            visit_counts[state] += 1

            next_state, reward_env, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            ep_s.append(state)
            ep_a.append(action)
            ep_lp.append(lp_old)
            ep_v.append(value_t[0].item())
            ep_r_env.append(float(reward_env))
            ep_r_train.append(float(reward_env) + r_int)
            ep_ns.append(int(next_state))
            ep_terminated.append(bool(terminated))
            ep_for_llm.append((state, action, float(reward_env), int(next_state)))
            ep_return_env += float(reward_env)
            state = next_state

        T = len(ep_s)

        # Compute V(s_{t+1}) for every step
        for i in range(T):
            if ep_terminated[i]:
                # Terminal state: bootstrap = 0
                ep_v_next.append(0.0)
            elif i + 1 < T:
                # Next step is still in this episode
                ep_v_next.append(ep_v[i + 1])
            else:
                # Episode ended by truncation / max_steps: bootstrap with V(next_state)
                ns_t = torch.tensor([ep_ns[i]], dtype=torch.long)
                with torch.no_grad():
                    _, _, _, ns_val = policy(ns_t)
                ep_v_next.append(ns_val[0].item())

        adv, ret = _compute_gae(
            np.array(ep_r_train, dtype=np.float32),
            np.array(ep_v,       dtype=np.float32),
            np.array(ep_v_next,  dtype=np.float32),
            np.array(ep_terminated, dtype=bool),
            gamma, gae_lambda,
        )

        buf_states.extend(ep_s)
        buf_actions.extend(ep_a)
        buf_lp_old.extend(ep_lp)
        buf_val_old.extend(ep_v)
        buf_r_env.extend(ep_r_env)
        buf_adv.extend(adv.tolist())
        buf_ret.extend(ret.tolist())
        buf_next_states.extend(ep_ns)

        episode_returns_env.append(ep_return_env)
        episode_lengths.append(T)
        episodes_for_llm.append(ep_for_llm)

    # Global advantage normalisation
    adv_arr = np.array(buf_adv, dtype=np.float32)
    if adv_arr.std() > 1e-8:
        adv_arr = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)

    rollout_data = {
        "states":        np.array(buf_states,    dtype=np.int64),
        "actions":       np.array(buf_actions,   dtype=np.int64),
        "log_probs_old": np.array(buf_lp_old,    dtype=np.float32),
        "advantages":    adv_arr,
        "returns":       np.array(buf_ret,       dtype=np.float32),
        "rewards_env":   np.array(buf_r_env,     dtype=np.float32),
        "next_states":   np.array(buf_next_states, dtype=np.int64),
    }
    return rollout_data, episode_returns_env, episode_lengths, episodes_for_llm


# ---------------------------------------------------------------------------
# PPO update
# ---------------------------------------------------------------------------

def ppo_update(
    policy: ModularPolicyPPO,
    optimizer,
    rollout_data: dict,
    lambdas: dict,
    ppo_clip: float,
    ppo_epochs: int,
    minibatch_size: int,
    value_coef: float,
    entropy_coef_t: float,
    aux_scale_t: float,
    max_grad_norm: float = 1.0,
) -> dict:
    """
    Run ppo_epochs of minibatch PPO updates.
    Returns averaged loss dict over all minibatches.
    """
    states_t   = torch.tensor(rollout_data["states"],        dtype=torch.long)
    actions_t  = torch.tensor(rollout_data["actions"],       dtype=torch.long)
    lp_old_t   = torch.tensor(rollout_data["log_probs_old"], dtype=torch.float32)
    adv_t      = torch.tensor(rollout_data["advantages"],    dtype=torch.float32)
    ret_t      = torch.tensor(rollout_data["returns"],       dtype=torch.float32)
    r_env_t    = torch.tensor(rollout_data["rewards_env"],   dtype=torch.float32)

    N = len(states_t)

    # ── Precompute global scalars (detached from graph) ──────────────────────
    r_mean     = r_env_t.mean()
    r_std      = r_env_t.std() + 1e-8
    bad_scores = torch.relu((r_mean - r_env_t) / r_std).detach()   # [N]

    sa_next: dict = defaultdict(set)
    for s, a, ns in zip(
        rollout_data["states"], rollout_data["actions"], rollout_data["next_states"]
    ):
        sa_next[(int(s), int(a))].add(int(ns))
    unc_scores = torch.tensor(
        [
            1.0 if len(sa_next[(int(s), int(a))]) > 1 else 0.0
            for s, a in zip(rollout_data["states"], rollout_data["actions"])
        ],
        dtype=torch.float32,
    ).detach()  # [N]

    loss_accum: dict = defaultdict(float)
    n_mb = 0

    for _ in range(ppo_epochs):
        idx = torch.randperm(N)
        for start in range(0, N, minibatch_size):
            mb = idx[start : start + minibatch_size]
            if len(mb) < 2:
                continue

            mb_s   = states_t[mb]
            mb_a   = actions_t[mb]
            mb_lp  = lp_old_t[mb]
            mb_adv = adv_t[mb]
            mb_ret = ret_t[mb]
            mb_bad = bad_scores[mb]
            mb_unc = unc_scores[mb]

            # ── Fresh forward pass (gradients live here) ─────────────────────
            final_logits, _, module_logits, values = policy(mb_s)

            dist   = Categorical(logits=final_logits)
            lp_new = dist.log_prob(mb_a)

            # ── PPO clip objective ────────────────────────────────────────────
            ratio    = torch.exp(lp_new - mb_lp)
            surr1    = ratio * mb_adv
            surr2    = torch.clamp(ratio, 1 - ppo_clip, 1 + ppo_clip) * mb_adv
            pol_loss = -torch.min(surr1, surr2).mean()

            # ── Value loss ────────────────────────────────────────────────────
            val_loss = F.mse_loss(values, mb_ret)

            # ── Entropy (main policy) ─────────────────────────────────────────
            entropy = dist.entropy().mean()

            L_PPO = pol_loss + value_coef * val_loss - entropy_coef_t * entropy

            # ── Goal module (REINFORCE-style with detached advantages) ─────────
            L_goal = -(
                Categorical(logits=module_logits["goal"]).log_prob(mb_a)
                * mb_adv.detach()
            ).mean()

            # ── Risk module ────────────────────────────────────────────────────
            risk_p_a = torch.softmax(module_logits["risk"], dim=-1)[
                torch.arange(len(mb_a)), mb_a
            ]
            L_risk = (mb_bad * risk_p_a).mean()

            # ── Exploration module (maximise entropy → minimise −entropy) ──────
            L_exploration = -Categorical(logits=module_logits["exploration"]).entropy().mean()

            # ── Uncertainty module ─────────────────────────────────────────────
            L_uncertainty = -(
                mb_unc * Categorical(logits=module_logits["uncertainty"]).entropy()
            ).mean()

            L_aux = (
                lambdas["goal"]        * L_goal
                + lambdas["risk"]        * L_risk
                + lambdas["exploration"] * L_exploration
                + lambdas["uncertainty"] * L_uncertainty
            )
            L_total = L_PPO + aux_scale_t * L_aux

            optimizer.zero_grad()
            L_total.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=max_grad_norm)
            optimizer.step()

            loss_accum["policy_loss"]   += pol_loss.item()
            loss_accum["value_loss"]    += val_loss.item()
            loss_accum["entropy"]       += entropy.item()
            loss_accum["L_goal"]        += L_goal.item()
            loss_accum["L_risk"]        += L_risk.item()
            loss_accum["L_exploration"] += L_exploration.item()
            loss_accum["L_total"]       += L_total.item()
            n_mb += 1

    n_mb = max(1, n_mb)
    return {k: v / n_mb for k, v in loss_accum.items()}


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run_training_loop(
    task: str,
    gym_env_name: str,
    logdir: str,
    num_updates: int          = 500,
    episodes_per_update: int  = 32,
    max_steps: int            = 200,
    gamma: float              = 0.99,
    gae_lambda: float         = 0.95,
    lr: float                 = 0.0007,
    hidden_dim: int           = 64,
    ppo_clip: float           = 0.2,
    ppo_epochs: int           = 4,
    minibatch_size: int       = 256,
    value_coef: float         = 0.5,
    entropy_coef: float       = 0.02,
    entropy_coef_final: float = 0.005,
    intrinsic_beta: float     = 0.05,
    epsilon_rollout: float    = 0.05,
    epsilon_rollout_final: float = 0.01,
    aux_scale: float          = 0.1,
    aux_scale_final: float    = 0.01,
    llm_interval: int         = 20,
    llm_model_name: str       = "deepseek-chat",
    blinder_seed: int         = 42,
    reward_binning: bool      = True,
    use_llm: bool             = True,
    fallback_on_llm_error: bool = True,
    lambda_mode: str          = "llm",
    min_exploration_lambda: float = 0.5,
    max_grad_norm: float      = 1.0,
    gym_env_kwargs: dict      = None,
    **kwargs,
):
    assert task == "ecmpg_ppo_blinded", f"Unexpected task: {task}"
    os.makedirs(logdir, exist_ok=True)

    # ── Environment ───────────────────────────────────────────────────────────
    _env_kwargs = gym_env_kwargs or {}
    env       = gym.make(gym_env_name, **_env_kwargs)
    n_states  = env.observation_space.n
    n_actions = env.action_space.n
    print(f"\nECMPG-PPO Blinded | {gym_env_name} {_env_kwargs or ''} | states={n_states} | actions={n_actions}")

    # ── Blinder ───────────────────────────────────────────────────────────────
    blinder = TabularProPSBlinder(
        states=list(range(n_states)),
        actions=list(range(n_actions)),
        seed=blinder_seed,
        reward_binning=reward_binning,
    )

    # ── Policy & optimiser ────────────────────────────────────────────────────
    policy    = ModularPolicyPPO(n_states=n_states, n_actions=n_actions, hidden_dim=hidden_dim)
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    print(f"  Policy params: {sum(p.numel() for p in policy.parameters()):,}")

    # ── LLM weighter ─────────────────────────────────────────────────────────
    effective_mode = lambda_mode if use_llm else "heuristic"
    weighter = LLMModuleWeighter(
        model_name=llm_model_name,
        lambda_mode=effective_mode,
        fallback_on_error=fallback_on_llm_error,
    )

    # ── Training state ────────────────────────────────────────────────────────
    lambdas:       dict  = {n: 1.0 for n in MODULE_NAMES}
    visit_counts:  np.ndarray = np.zeros(n_states, dtype=np.int64)
    all_returns_env: list = []
    lambda_history:  list = []
    evidence_history: list = []
    diagnostics:     list = []

    recent_eps_det:  list = []
    recent_returns:  list = []
    max_recent       = 6 * episodes_per_update

    llm_prompts_file = open(f"{logdir}/llm_prompts.txt", "w")
    print(f"  Lambda mode: {effective_mode} | min_exploration_lambda={min_exploration_lambda}\n")

    for update_idx in range(num_updates):
        progress = update_idx / max(1, num_updates - 1)

        # Anneal schedules
        epsilon_t      = epsilon_rollout + progress * (epsilon_rollout_final - epsilon_rollout)
        entropy_coef_t = entropy_coef    + progress * (entropy_coef_final    - entropy_coef)
        aux_scale_t    = aux_scale       + progress * (aux_scale_final        - aux_scale)

        # Enforce minimum exploration lambda
        lam_eff = dict(lambdas)
        lam_eff["exploration"] = max(lambdas["exploration"], min_exploration_lambda)

        # ── Collect rollout ───────────────────────────────────────────────────
        rollout_data, ep_returns_env, ep_lengths, eps_for_llm = collect_rollout(
            env, policy, visit_counts,
            episodes_per_update, max_steps,
            epsilon_t, intrinsic_beta, gamma, gae_lambda,
        )

        all_returns_env.extend(ep_returns_env)

        # ── PPO update ────────────────────────────────────────────────────────
        loss_dict = ppo_update(
            policy, optimizer, rollout_data, lam_eff,
            ppo_clip, ppo_epochs, minibatch_size,
            value_coef, entropy_coef_t, aux_scale_t,
            max_grad_norm=max_grad_norm,
        )

        # ── Sliding window for LLM summaries ─────────────────────────────────
        recent_eps_det.extend(eps_for_llm)
        recent_returns.extend(ep_returns_env)
        if len(recent_eps_det) > max_recent:
            recent_eps_det = recent_eps_det[-max_recent:]
            recent_returns = recent_returns[-max_recent:]

        # ── LLM lambda update ─────────────────────────────────────────────────
        if update_idx > 0 and update_idx % llm_interval == 0:
            eps_tuples = [
                [(s, a, r, ns) for s, a, r, ns in ep]
                for ep in recent_eps_det
            ]
            summary = build_blind_summary(
                eps_tuples, blinder, recent_returns[-len(eps_tuples):]
            )
            prompt_save = f"{logdir}/prompt_{update_idx:04d}.txt"
            weights = weighter.get_weights(summary, prompt_save_path=prompt_save)

            evidence = weights.pop("evidence", [])
            new_lam  = {k: v for k, v in weights.items() if k in MODULE_NAMES}
            # Apply min_exploration_lambda
            new_lam["exploration"] = max(new_lam["exploration"], min_exploration_lambda)
            lambdas = new_lam

            lambda_history.append({"update": update_idx, "lambdas": dict(lambdas)})
            evidence_history.append({"update": update_idx, "evidence": evidence})

            prompt_text = weighter.build_prompt(summary)
            llm_prompts_file.write(f"\n{'='*60}\n=== Update {update_idx} ===\n{prompt_text}\n")
            llm_prompts_file.flush()

            print(f"  [LLM @{update_idx:4d}] lambdas={lambdas}")
            for e in evidence[:2]:
                print(f"    · {e}")

        # ── Diagnostics ───────────────────────────────────────────────────────
        mean_ret = float(np.mean(ep_returns_env))
        diagnostics.append({
            "update":       update_idx,
            "mean_return":  mean_ret,
            "mean_ep_len":  float(np.mean(ep_lengths)),
            "epsilon":      round(epsilon_t, 4),
            "entropy_coef": round(entropy_coef_t, 5),
            "aux_scale":    round(aux_scale_t, 5),
            "lambdas":      dict(lambdas),
            **loss_dict,
        })

        if update_idx % 10 == 0:
            print(
                f"  Update {update_idx:4d} | ret={mean_ret:8.1f} | "
                f"ep_len={np.mean(ep_lengths):.0f} | "
                f"pol={loss_dict['policy_loss']:6.4f} | "
                f"val={loss_dict['value_loss']:6.4f} | "
                f"ent={loss_dict['entropy']:.3f} | "
                f"ε={epsilon_t:.3f}"
            )

    # ── Save outputs ──────────────────────────────────────────────────────────
    env.close()
    llm_prompts_file.close()

    torch.save(policy.state_dict(), f"{logdir}/policy_final.pt")
    np.save(f"{logdir}/returns.npy", np.array(all_returns_env))

    with open(f"{logdir}/lambda_history.json",  "w") as f: json.dump(lambda_history,   f, indent=2)
    with open(f"{logdir}/evidence_history.json", "w") as f: json.dump(evidence_history, f, indent=2)
    with open(f"{logdir}/diagnostics.json",      "w") as f: json.dump(diagnostics,      f, indent=2)

    final_mean = float(np.mean(all_returns_env[-10 * episodes_per_update:]))
    print(f"\nTraining complete. Logs → {logdir}/")
    print(f"Final 10-update mean return: {final_mean:.1f}")
