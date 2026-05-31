"""
ecmpg_runner.py  –  Evidence-Calibrated Modular Policy Gradient (ECMPG)

Training loop:
  1. Collect episodes under the current modular policy.
  2. Compute REINFORCE + modular auxiliary losses scaled by lambda weights.
  3. Every llm_interval updates, anonymise recent trajectories via the blinder
     and call the LLM to update lambda weights.
  4. Save returns, lambda history, evidence, diagnostics, and LLM prompts.

The LLM never sees policy parameters — only anonymous trajectory summaries.
It only outputs module weights; the policy is trained entirely by PyTorch.
"""

import os
import json
from collections import defaultdict

import numpy as np
import torch
import torch.optim as optim
from torch.distributions import Categorical
import gymnasium as gym

from agent.policy.modular_policy_gradient import ModularPolicy, MODULE_NAMES
from agent.policy.blinder import TabularProPSBlinder
from agent.policy.blind_trajectory_summary import build_blind_summary
from agent.policy.llm_module_weighting import LLMModuleWeighter


# ---------------------------------------------------------------------------
# Episode collection
# ---------------------------------------------------------------------------

def collect_episode(env, policy: ModularPolicy, max_steps: int):
    """
    Roll out one episode.

    Returns:
        episode_data: list of step dicts containing gradient-connected tensors
                      and plain Python values.
        total_reward: float
    """
    state, _ = env.reset()
    episode_data = []
    total_reward = 0.0
    done = False

    for _ in range(max_steps):
        if done:
            break
        state_t = torch.tensor([state], dtype=torch.long)
        final_logits, _, module_logits = policy(state_t)

        # Build distributions from per-module logits (squeeze batch dim)
        final_dist = Categorical(logits=final_logits[0])          # [n_actions]
        goal_dist  = Categorical(logits=module_logits["goal"][0])

        action_t = final_dist.sample()                            # scalar tensor
        action   = action_t.item()

        log_prob_final = final_dist.log_prob(action_t)            # scalar, with grad
        log_prob_goal  = goal_dist.log_prob(action_t)             # scalar, with grad

        # Softmax probability (not log) of chosen action under risk head
        risk_probs      = torch.softmax(module_logits["risk"][0], dim=-1)  # [A]
        prob_risk_action = risk_probs[action]                     # scalar, with grad

        # Full logits kept for entropy computation (gradients intact)
        expl_logits = module_logits["exploration"][0]             # [A], with grad
        unc_logits  = module_logits["uncertainty"][0]             # [A], with grad

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        episode_data.append(
            {
                # Plain values (no gradient needed)
                "state":      state,
                "action":     action,
                "reward":     float(reward),
                "next_state": int(next_state),
                # Gradient-connected tensors
                "log_prob_final":  log_prob_final,
                "log_prob_goal":   log_prob_goal,
                "prob_risk_action": prob_risk_action,
                "expl_logits":     expl_logits,
                "unc_logits":      unc_logits,
            }
        )

        state = next_state
        total_reward += float(reward)

    return episode_data, total_reward


# ---------------------------------------------------------------------------
# Loss computation
# ---------------------------------------------------------------------------

def compute_losses(episodes_data, lambdas: dict, aux_scale: float, gamma: float):
    """
    Compute:
        L_PG          – REINFORCE with advantage
        L_goal        – goal module REINFORCE
        L_risk        – penalise actions before unusually bad rewards
        L_exploration – maximise entropy of exploration module
        L_uncertainty – maximise entropy for stochastic-looking (s,a) pairs
        L_total = L_PG + aux_scale * Σ_k λ_k L_k

    Returns:
        (L_total tensor, loss_dict with plain floats)
    """
    # Accumulate per-step quantities across all episodes
    all_returns      = []
    all_lp_final     = []
    all_lp_goal      = []
    all_prob_risk    = []
    all_expl_logits  = []
    all_unc_logits   = []
    all_rewards      = []
    all_states       = []
    all_actions      = []
    all_next_states  = []

    for ep in episodes_data:
        if not ep:
            continue
        rewards = [s["reward"] for s in ep]
        G, returns = 0.0, []
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)

        all_returns.extend(returns)
        all_lp_final.extend(    [s["log_prob_final"]   for s in ep])
        all_lp_goal.extend(     [s["log_prob_goal"]    for s in ep])
        all_prob_risk.extend(   [s["prob_risk_action"] for s in ep])
        all_expl_logits.extend( [s["expl_logits"]      for s in ep])
        all_unc_logits.extend(  [s["unc_logits"]        for s in ep])
        all_rewards.extend(rewards)
        all_states.extend(  [s["state"]      for s in ep])
        all_actions.extend( [s["action"]     for s in ep])
        all_next_states.extend([s["next_state"] for s in ep])

    if not all_lp_final:
        dummy = torch.tensor(0.0, requires_grad=True)
        zero  = {k: 0.0 for k in ["L_PG","L_goal","L_risk","L_exploration","L_uncertainty","L_total"]}
        return dummy, zero

    # ── Advantages (detached constant) ──────────────────────────────────────
    adv = torch.tensor(all_returns, dtype=torch.float32)
    if adv.numel() > 1 and adv.std() > 1e-8:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    adv = adv.detach()

    # ── L_PG ────────────────────────────────────────────────────────────────
    lp_final = torch.stack(all_lp_final)          # [N]
    L_PG = -(lp_final * adv).mean()

    # ── L_goal ──────────────────────────────────────────────────────────────
    lp_goal = torch.stack(all_lp_goal)            # [N]
    L_goal = -(lp_goal * adv).mean()

    # ── L_risk ──────────────────────────────────────────────────────────────
    r_t    = torch.tensor(all_rewards, dtype=torch.float32)
    r_mean, r_std = r_t.mean(), r_t.std() + 1e-8
    bad    = torch.relu((r_mean - r_t) / r_std).detach()   # [N], detached
    p_risk = torch.stack(all_prob_risk)                     # [N], with grad
    L_risk = (bad * p_risk).mean()

    # ── L_exploration: minimize −entropy → maximise entropy ─────────────────
    expl   = torch.stack(all_expl_logits)                   # [N, A]
    ep_    = torch.softmax(expl, dim=-1)
    ep_ent = -(ep_ * torch.log(ep_ + 1e-8)).sum(dim=-1)    # [N]
    L_exploration = -ep_ent.mean()

    # ── L_uncertainty: entropy weighted by stochasticity score ──────────────
    sa_next: dict = defaultdict(set)
    for s, a, ns in zip(all_states, all_actions, all_next_states):
        sa_next[(s, a)].add(ns)
    unc_scores = torch.tensor(
        [1.0 if len(sa_next[(s, a)]) > 1 else 0.0
         for s, a in zip(all_states, all_actions)],
        dtype=torch.float32,
    ).detach()
    unc    = torch.stack(all_unc_logits)                    # [N, A]
    up_    = torch.softmax(unc, dim=-1)
    up_ent = -(up_ * torch.log(up_ + 1e-8)).sum(dim=-1)    # [N]
    L_uncertainty = -(unc_scores * up_ent).mean()

    # ── Total ────────────────────────────────────────────────────────────────
    L_total = L_PG + aux_scale * (
        lambdas["goal"]        * L_goal
        + lambdas["risk"]        * L_risk
        + lambdas["exploration"] * L_exploration
        + lambdas["uncertainty"] * L_uncertainty
    )

    return L_total, {
        "L_PG":          float(L_PG.item()),
        "L_goal":        float(L_goal.item()),
        "L_risk":        float(L_risk.item()),
        "L_exploration": float(L_exploration.item()),
        "L_uncertainty": float(L_uncertainty.item()),
        "L_total":       float(L_total.item()),
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run_training_loop(
    task: str,
    gym_env_name: str,
    logdir: str,
    num_updates: int          = 400,
    episodes_per_update: int  = 32,
    max_steps: int            = 200,
    gamma: float              = 0.99,
    lr: float                 = 0.003,
    hidden_dim: int           = 64,
    aux_scale: float          = 0.1,
    aux_scale_final: float    = 0.01,   # aux_scale anneals linearly to this
    llm_interval: int         = 20,
    llm_model_name: str       = "deepseek-chat",
    blinder_seed: int         = 42,
    reward_binning: bool      = True,
    use_llm: bool             = True,
    fallback_on_llm_error: bool = True,
    lambda_mode: str          = "llm",
    gym_env_kwargs: dict      = None,
    **kwargs,
):
    assert task == "ecmpg_blinded", f"Unexpected task: {task}"
    os.makedirs(logdir, exist_ok=True)

    # ── Environment ──────────────────────────────────────────────────────────
    _env_kwargs = gym_env_kwargs or {}
    env = gym.make(gym_env_name, **_env_kwargs)
    n_states  = env.observation_space.n
    n_actions = env.action_space.n
    print(f"\nECMPG Blinded | {gym_env_name} {_env_kwargs or ''} | states={n_states} | actions={n_actions}")

    # ── Blinder ──────────────────────────────────────────────────────────────
    blinder = TabularProPSBlinder(
        states=list(range(n_states)),
        actions=list(range(n_actions)),
        seed=blinder_seed,
        reward_binning=reward_binning,
    )

    # ── Policy & optimiser ───────────────────────────────────────────────────
    policy    = ModularPolicy(n_states=n_states, n_actions=n_actions, hidden_dim=hidden_dim)
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    print(f"  Policy params: {sum(p.numel() for p in policy.parameters()):,}")

    # ── LLM module weighter ──────────────────────────────────────────────────
    effective_mode = lambda_mode if use_llm else "heuristic"
    weighter = LLMModuleWeighter(
        model_name=llm_model_name,
        lambda_mode=effective_mode,
        fallback_on_error=fallback_on_llm_error,
    )

    # ── Training state ───────────────────────────────────────────────────────
    lambdas: dict    = {n: 1.0 for n in MODULE_NAMES}
    all_returns      = []
    lambda_history   = []
    evidence_history = []
    diagnostics      = []

    # Sliding window of detached episode records for LLM summaries
    recent_eps_det: list = []   # list[list[dict(state,action,reward,next_state)]]
    recent_returns:  list = []
    max_recent = 6 * episodes_per_update

    llm_prompts_file = open(f"{logdir}/llm_prompts.txt", "w")
    print(f"  Lambda mode: {effective_mode}\n")

    for update_idx in range(num_updates):
        # ── Anneal aux_scale linearly from aux_scale → aux_scale_final ───────
        progress   = update_idx / max(1, num_updates - 1)
        current_aux = aux_scale + progress * (aux_scale_final - aux_scale)

        # ── Collect ──────────────────────────────────────────────────────────
        optimizer.zero_grad()

        update_eps_grad: list = []   # episodes with gradient tensors
        update_eps_det:  list = []   # detached copies for LLM
        update_returns:  list = []

        for _ in range(episodes_per_update):
            ep_data, ep_ret = collect_episode(env, policy, max_steps)
            update_eps_grad.append(ep_data)
            update_returns.append(ep_ret)
            # Detached copy (only plain values)
            update_eps_det.append(
                [{"state": s["state"], "action": s["action"],
                  "reward": s["reward"], "next_state": s["next_state"]}
                 for s in ep_data]
            )

        all_returns.extend(update_returns)

        # ── Loss & backprop ───────────────────────────────────────────────────
        L_total, loss_dict = compute_losses(update_eps_grad, lambdas, current_aux, gamma)
        L_total.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()

        # ── Update sliding window ─────────────────────────────────────────────
        recent_eps_det.extend(update_eps_det)
        recent_returns.extend(update_returns)
        if len(recent_eps_det) > max_recent:
            recent_eps_det = recent_eps_det[-max_recent:]
            recent_returns = recent_returns[-max_recent:]

        # ── LLM lambda update ─────────────────────────────────────────────────
        if update_idx > 0 and update_idx % llm_interval == 0:
            eps_tuples = [
                [(s["state"], s["action"], s["reward"], s["next_state"]) for s in ep]
                for ep in recent_eps_det
            ]
            rets_for_summary = recent_returns[-len(eps_tuples):]
            summary = build_blind_summary(eps_tuples, blinder, rets_for_summary)

            prompt_save = f"{logdir}/prompt_{update_idx:04d}.txt"
            weights = weighter.get_weights(summary, prompt_save_path=prompt_save)

            evidence = weights.pop("evidence", [])
            lambdas  = {k: v for k, v in weights.items() if k in MODULE_NAMES}

            lambda_history.append({"update": update_idx, "lambdas": dict(lambdas)})
            evidence_history.append({"update": update_idx, "evidence": evidence})

            # Log prompt text
            prompt_text = weighter.build_prompt(summary)
            llm_prompts_file.write(
                f"\n{'='*60}\n=== Update {update_idx} ===\n{prompt_text}\n"
            )
            llm_prompts_file.flush()

            print(f"  [LLM @{update_idx:4d}] lambdas={lambdas}")
            if evidence:
                for e in evidence[:2]:
                    print(f"    · {e}")

        # ── Diagnostics ───────────────────────────────────────────────────────
        mean_return = float(np.mean(update_returns))
        diagnostics.append(
            {"update": update_idx, "mean_return": mean_return,
             "aux_scale": round(current_aux, 5),
             "lambdas": dict(lambdas), **loss_dict}
        )

        if update_idx % 10 == 0:
            print(
                f"  Update {update_idx:4d} | ret={mean_return:8.1f} | "
                f"L_PG={loss_dict['L_PG']:7.4f} | "
                f"λ_risk={lambdas.get('risk',1.0):.2f} | "
                f"λ_expl={lambdas.get('exploration',1.0):.2f}"
            )

    # ── Save outputs ─────────────────────────────────────────────────────────
    env.close()
    llm_prompts_file.close()

    torch.save(policy.state_dict(), f"{logdir}/policy_final.pt")
    np.save(f"{logdir}/returns.npy", np.array(all_returns))

    with open(f"{logdir}/lambda_history.json", "w") as f:
        json.dump(lambda_history, f, indent=2)
    with open(f"{logdir}/evidence_history.json", "w") as f:
        json.dump(evidence_history, f, indent=2)
    with open(f"{logdir}/diagnostics.json", "w") as f:
        json.dump(diagnostics, f, indent=2)

    final_mean = float(np.mean(all_returns[-10 * episodes_per_update:]))
    print(f"\nTraining complete. Logs → {logdir}/")
    print(f"Final 10-update mean return: {final_mean:.1f}")
