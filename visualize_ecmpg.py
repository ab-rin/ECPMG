"""
visualize_ecmpg.py  –  Generic ECMPG / ECMPG-PPO training run visualizer.

Works with any discrete-state, discrete-action Gymnasium environment.
Grid envs (FrozenLake, CliffWalking) get a per-cell arrow map and animated GIF.
All other envs get a state-visitation heatmap + cumulative return plot.

Outputs saved to <logdir>/plots/:
  training_curves.png
  lambda_detail.png
  policy_grid.png         (arrow grid for known grid envs; bar chart otherwise)
  final_frame.png         (grid frame or return+visitation chart)
  policy_rollout.gif      (grid envs only)

Usage:
    python visualize_ecmpg.py --logdir logs/ecmpg_ppo_blinded_frozenlake \\
                               --gym_env_name FrozenLake-v1
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.animation as animation
import numpy as np
import torch
import gymnasium as gym

from agent.policy.modular_policy_gradient import ModularPolicy, ModularPolicyPPO, MODULE_NAMES

MODULE_COLORS = {
    "goal":        "#2196F3",
    "risk":        "#F44336",
    "exploration": "#4CAF50",
    "uncertainty": "#FF9800",
}

# Action → (col_delta, row_delta) in matplotlib plot coords (y increases upward)
_ACTION_DXDY = {
    "CliffWalking": {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)},   # UP/RIGHT/DOWN/LEFT
    "FrozenLake":   {0: (-1, 0), 1: (0, -1), 2: (1, 0), 3: (0, 1)},   # LEFT/DOWN/RIGHT/UP
}

_CELL_FACE = {
    "S": "#BBDEFB",   # start  – blue
    "G": "#C8E6C9",   # goal   – green
    "H": "#FFCDD2",   # hole   – red
    "C": "#FFCDD2",   # cliff  – red
    "F": "#FAFAFA",   # frozen – white
    " ": "#FAFAFA",   # normal – white
}

_CELL_TEXT = {
    "S": ("START", "#0D47A1"),
    "G": ("GOAL",  "#1B5E20"),
    "H": ("H",     "#C62828"),
    "C": ("CLIFF", "#C62828"),
}


# ---------------------------------------------------------------------------
# Environment layout detection
# ---------------------------------------------------------------------------

def detect_env_layout(gym_env_name: str, gym_env_kwargs: dict = None):
    """
    Returns a dict with grid layout info, or None for non-grid envs.

    Keys:
        rows, cols      – grid dimensions
        cell_types      – dict state_id -> char ('S','G','H','F','C',' ')
        action_dxdy     – dict action -> (dx, dy) in plot coords, or None
        terminal_bad    – set of bad-terminal state ids (holes / cliff)
        goal_states     – set of goal state ids
        start_states    – set of start state ids
    """
    env = gym.make(gym_env_name, **(gym_env_kwargs or {}))
    n_states = env.observation_space.n
    layout = None

    # FrozenLake-style envs expose env.unwrapped.desc
    if hasattr(env.unwrapped, "desc"):
        desc = env.unwrapped.desc
        rows, cols = desc.shape
        if rows * cols == n_states:
            cell_types = {}
            terminal_bad, goal_states, start_states = set(), set(), set()
            for r in range(rows):
                for c in range(cols):
                    s  = r * cols + c
                    ch = desc[r, c].decode("utf-8")
                    cell_types[s] = ch
                    if ch == "H":
                        terminal_bad.add(s)
                    elif ch == "G":
                        goal_states.add(s)
                    elif ch == "S":
                        start_states.add(s)
            env_key = next((k for k in _ACTION_DXDY if k in gym_env_name), None)
            layout = dict(
                rows=rows, cols=cols, cell_types=cell_types,
                action_dxdy=_ACTION_DXDY.get(env_key),
                terminal_bad=terminal_bad,
                goal_states=goal_states,
                start_states=start_states,
            )

    # CliffWalking
    elif "CliffWalking" in gym_env_name and n_states == 48:
        rows, cols = 4, 12
        cliff = set(range(37, 47))
        goal  = {47}
        start = {36}
        cell_types = {}
        for s in range(n_states):
            if s in cliff:
                cell_types[s] = "C"
            elif s in goal:
                cell_types[s] = "G"
            elif s in start:
                cell_types[s] = "S"
            else:
                cell_types[s] = " "
        layout = dict(
            rows=rows, cols=cols, cell_types=cell_types,
            action_dxdy=_ACTION_DXDY["CliffWalking"],
            terminal_bad=cliff,
            goal_states=goal,
            start_states=start,
        )

    env.close()
    return layout


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _smooth(arr, w=10):
    if len(arr) < w:
        return np.array(arr)
    return np.convolve(arr, np.ones(w) / w, mode="valid")


def _load_policy(logdir, n_states, n_actions, hidden_dim):
    ckpt = os.path.join(logdir, "policy_final.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(
            f"No checkpoint at {ckpt}. "
            "Make sure training has finished (policy_final.pt is saved at the end)."
        )
    state_dict = torch.load(ckpt, map_location="cpu", weights_only=True)
    if any(k.startswith("value_head") for k in state_dict):
        print("  Detected ModularPolicyPPO checkpoint (value head found).")
        policy = ModularPolicyPPO(n_states=n_states, n_actions=n_actions, hidden_dim=hidden_dim)
    else:
        policy = ModularPolicy(n_states=n_states, n_actions=n_actions, hidden_dim=hidden_dim)
    policy.load_state_dict(state_dict)
    policy.eval()
    return policy


def _get_all_actions(policy, n_states):
    return {s: policy.act(s) for s in range(n_states)}


# ---------------------------------------------------------------------------
# Figure 1: Training curves  (fully generic)
# ---------------------------------------------------------------------------

def plot_training_curves(logdir, diagnostics, lambda_history):
    updates = [d["update"]      for d in diagnostics]
    returns = [d["mean_return"] for d in diagnostics]

    lam_updates = [lh["update"] for lh in lambda_history]
    lam_vals = {
        n: [lh["lambdas"].get(n, 1.0) for lh in lambda_history]
        for n in MODULE_NAMES
    }

    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=False)
    fig.suptitle("ECMPG – Training Progress", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.plot(updates, returns, alpha=0.25, color="steelblue", linewidth=0.8)
    sm = _smooth(returns, 10)
    ax.plot(updates[len(updates) - len(sm):], sm,
            color="steelblue", linewidth=2, label="10-update mean")
    ax.set_ylabel("Mean Return per Update")
    ax.set_title("Episode Returns")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.25)

    ax = axes[1]
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.4, label="baseline λ=1")
    for name in MODULE_NAMES:
        ax.step(lam_updates, lam_vals[name], where="post",
                label=name, color=MODULE_COLORS[name], linewidth=2)
    ax.set_ylabel("Lambda weight"); ax.set_ylim(-0.1, 2.3)
    ax.set_title("Module Lambda Weights assigned by LLM")
    ax.legend(fontsize=9, ncol=5); ax.grid(True, alpha=0.25)

    ax = axes[2]
    # Support both REINFORCE (L_PG) and PPO (policy_loss) key names
    loss_cfg = [
        ("L_PG",          "navy",    "L_PG (REINFORCE)"),
        ("policy_loss",   "navy",    "policy_loss (PPO)"),
        ("L_risk",        "#F44336", "L_risk"),
        ("L_exploration", "#4CAF50", "L_exploration"),
        ("L_goal",        "#2196F3", "L_goal"),
    ]
    for key, color, label in loss_cfg:
        vals = [d.get(key) for d in diagnostics]
        if any(v is not None for v in vals):
            vals = [v if v is not None else 0.0 for v in vals]
            ax.plot(updates, vals, alpha=0.7, linewidth=1, label=label, color=color)
    ax.set_ylabel("Loss value"); ax.set_xlabel("Update")
    ax.set_title("Loss Components")
    ax.legend(fontsize=8, ncol=2); ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out = os.path.join(logdir, "plots", "training_curves.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {out}")


# ---------------------------------------------------------------------------
# Figure 2: Policy map
# ---------------------------------------------------------------------------

def plot_policy_grid(logdir, policy_actions, n_states, env_layout):
    if env_layout is not None:
        _plot_policy_grid_cells(logdir, policy_actions, env_layout)
    else:
        _plot_policy_bar(logdir, policy_actions, n_states)


def _plot_policy_grid_cells(logdir, policy_actions, layout):
    rows, cols   = layout["rows"], layout["cols"]
    cell_types   = layout["cell_types"]
    action_dxdy  = layout["action_dxdy"]
    terminal_bad = layout["terminal_bad"]

    fw = max(10, cols * 1.2)
    fh = max(4,  rows * 1.2) + 1.5
    fig, ax = plt.subplots(figsize=(fw, fh))
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.set_aspect("equal")
    ax.set_title("Final Policy – one arrow per state\n"
                 "(real action space, not anonymised)",
                 fontsize=11, fontweight="bold")

    for r in range(rows + 1):
        ax.axhline(r - 0.5, color="#ccc", linewidth=0.5)
    for c in range(cols + 1):
        ax.axvline(c - 0.5, color="#ccc", linewidth=0.5)

    for s in range(rows * cols):
        row = s // cols
        col = s % cols
        pr  = rows - 1 - row            # flip: row 0 displayed at top
        ct  = cell_types.get(s, " ")

        ax.add_patch(mpatches.FancyBboxPatch(
            (col - 0.47, pr - 0.47), 0.94, 0.94,
            boxstyle="round,pad=0.02",
            facecolor=_CELL_FACE.get(ct, "#FAFAFA"),
            edgecolor="#ddd", linewidth=0.8,
        ))

        if ct in _CELL_TEXT:
            label, color = _CELL_TEXT[ct]
            ax.text(col, pr, label, ha="center", va="center",
                    fontsize=6.5, fontweight="bold", color=color)

        if s not in terminal_bad:
            a = policy_actions[s]
            if action_dxdy is not None:
                dx, dy = action_dxdy.get(a, (0, 0))
                if dx != 0 or dy != 0:
                    ax.annotate(
                        "",
                        xy=(col + dx * 0.32, pr + dy * 0.32),
                        xytext=(col - dx * 0.16, pr - dy * 0.16),
                        arrowprops=dict(arrowstyle="->", color="#1565C0", lw=1.6),
                    )
                else:
                    ax.text(col, pr, str(a), ha="center", va="center",
                            fontsize=8, color="#555")
            else:
                # Unknown action mapping – show action id
                ax.text(col, pr, str(a), ha="center", va="center",
                        fontsize=8, color="#333")

        ax.text(col + 0.42, pr + 0.42, str(s),
                ha="right", va="top", fontsize=5, color="#aaa")

    present_types = set(cell_types.values())
    legend_patches = [
        mpatches.Patch(facecolor=_CELL_FACE[k], label=_CELL_TEXT[k][0])
        for k in _CELL_TEXT
        if k in present_types
    ]
    if legend_patches:
        ax.legend(handles=legend_patches, loc="upper right", fontsize=8)

    ax.set_xticks(range(cols))
    ax.set_xticklabels([f"C{c}" for c in range(cols)], fontsize=7)
    ax.set_yticks(range(rows))
    ax.set_yticklabels([f"R{rows-1-r}" for r in range(rows)], fontsize=7)

    plt.tight_layout()
    out = os.path.join(logdir, "plots", "policy_grid.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {out}")


def _plot_policy_bar(logdir, policy_actions, n_states):
    """Fallback for non-grid envs: coloured bar chart, one bar per state."""
    states    = list(range(n_states))
    actions   = [policy_actions[s] for s in states]
    n_actions = max(actions) + 1
    colors    = plt.cm.tab10(np.linspace(0, 1, max(n_actions, 2)))

    fig, ax = plt.subplots(figsize=(min(24, max(10, n_states // 3)), 4))
    ax.bar(states, [1] * n_states,
           color=[colors[actions[s]] for s in states],
           edgecolor="white", linewidth=0.4)
    ax.set_xlabel("State")
    ax.set_title("Final Policy – action chosen per state")
    ax.set_yticks([])

    patches = [mpatches.Patch(color=colors[a], label=f"Action {a}") for a in range(n_actions)]
    ax.legend(handles=patches, fontsize=9, loc="upper right")

    plt.tight_layout()
    out = os.path.join(logdir, "plots", "policy_grid.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {out}")


# ---------------------------------------------------------------------------
# Grid cell renderer  (shared by grid rollout animation)
# ---------------------------------------------------------------------------

def _draw_grid_generic(ax, agent_state, cum_return, step, total_steps,
                        visited, rows, cols, cell_types):
    ax.cla()
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.set_aspect("equal")
    ax.set_title(f"Step {step}/{total_steps}  |  return: {cum_return:.1f}", fontsize=10)
    ax.axis("off")

    for s in range(rows * cols):
        row = s // cols
        col = s % cols
        pr  = rows - 1 - row
        ct  = cell_types.get(s, " ")

        # Visited trail only on passable cells
        if s in visited and ct in ("F", " "):
            fc = "#E3F2FD"
        else:
            fc = _CELL_FACE.get(ct, "#FAFAFA")

        ax.add_patch(mpatches.FancyBboxPatch(
            (col - 0.47, pr - 0.47), 0.94, 0.94,
            boxstyle="round,pad=0.02",
            facecolor=fc, edgecolor="#ccc", linewidth=0.6,
        ))

        if s == agent_state:
            ax.plot(col, pr, "o", markersize=20, color="#1565C0",
                    markeredgecolor="white", markeredgewidth=2, zorder=5)
            ax.text(col, pr, "A", ha="center", va="center",
                    fontsize=7, fontweight="bold", color="white", zorder=6)
        elif ct in _CELL_TEXT:
            label, color = _CELL_TEXT[ct]
            ax.text(col, pr, label, ha="center", va="center",
                    fontsize=6.5, fontweight="bold", color=color)

    for r in range(rows + 1):
        ax.axhline(r - 0.5, color="#ddd", linewidth=0.5, zorder=0)
    for c in range(cols + 1):
        ax.axvline(c - 0.5, color="#ddd", linewidth=0.5, zorder=0)


# ---------------------------------------------------------------------------
# Figure 3 + optional GIF: Rollout
# ---------------------------------------------------------------------------

def render_rollout(logdir, policy, gym_env_name, n_states, max_steps, env_layout,
                   gym_env_kwargs=None):
    env = gym.make(gym_env_name, **(gym_env_kwargs or {}))
    state, _ = env.reset()

    trajectory   = [state]
    cum_rewards  = [0.0]
    visit_hist   = np.zeros(n_states, dtype=int)
    visit_hist[state] += 1
    done = False

    while not done and len(trajectory) <= max_steps:
        action = policy.act(state)
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        trajectory.append(state)
        cum_rewards.append(cum_rewards[-1] + float(reward))
        visit_hist[state] += 1

    env.close()
    total   = cum_rewards[-1]
    n_steps = len(trajectory) - 1
    goal_states = env_layout["goal_states"] if env_layout else set()
    succeeded   = state in goal_states
    print(f"  Rollout: {n_steps} steps | return={total:.1f} | "
          f"{'reached GOAL ✓' if succeeded else 'did not reach goal'}")

    if env_layout is not None:
        _render_rollout_grid(logdir, trajectory, cum_rewards,
                             n_steps, total, succeeded, env_layout)
    else:
        _render_rollout_bar(logdir, trajectory, cum_rewards,
                            visit_hist, n_steps, total, n_states)


def _render_rollout_grid(logdir, trajectory, cum_rewards,
                          n_steps, total, succeeded, layout):
    rows, cols, cell_types = layout["rows"], layout["cols"], layout["cell_types"]
    fw = max(10, cols * 1.2)
    fh = max(4,  rows * 1.2) + 1

    # Final frame PNG
    fig, ax = plt.subplots(figsize=(fw, fh))
    visited = set(trajectory[:-1])
    _draw_grid_generic(ax, trajectory[-1], total, n_steps, n_steps,
                       visited, rows, cols, cell_types)
    fig.suptitle(
        f"Final state – {'GOAL reached ✓' if succeeded else 'episode ended'} "
        f"| return={total:.1f} | steps={n_steps}",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout()
    out_png = os.path.join(logdir, "plots", "final_frame.png")
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {out_png}")

    # GIF
    fig2, ax2 = plt.subplots(figsize=(fw, fh))
    plt.tight_layout()
    visited_so_far: set = set()

    def _update(i):
        visited_so_far.clear()
        visited_so_far.update(trajectory[:i])
        _draw_grid_generic(ax2, trajectory[i], cum_rewards[i], i, n_steps,
                           visited_so_far, rows, cols, cell_types)

    anim = animation.FuncAnimation(
        fig2, _update, frames=len(trajectory), interval=300, blit=False
    )
    out_gif = os.path.join(logdir, "plots", "policy_rollout.gif")
    try:
        anim.save(out_gif, writer="pillow", fps=4)
        print(f"  [saved] {out_gif}")
    except Exception as e:
        print(f"  GIF save failed: {e}")
    plt.close()


def _render_rollout_bar(logdir, trajectory, cum_rewards,
                         visit_hist, n_steps, total, n_states):
    """Fallback for non-grid envs: return curve + state visitation histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    ax = axes[0]
    ax.plot(range(len(cum_rewards)), cum_rewards, color="steelblue", linewidth=1.5)
    ax.set_xlabel("Step"); ax.set_ylabel("Cumulative return")
    ax.set_title(f"Rollout – {n_steps} steps | total return = {total:.1f}")
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    ax.bar(range(n_states), visit_hist, color="steelblue", alpha=0.7)
    ax.set_xlabel("State"); ax.set_ylabel("Visit count")
    ax.set_title("State visitation")
    ax.grid(True, alpha=0.25, axis="y")

    plt.tight_layout()
    out_png = os.path.join(logdir, "plots", "final_frame.png")
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {out_png}")


# ---------------------------------------------------------------------------
# Lambda detail (generic)
# ---------------------------------------------------------------------------

def plot_lambda_detail(logdir, lambda_history, evidence_history):
    if not lambda_history:
        return
    lam_updates = [lh["update"] for lh in lambda_history]
    ev_map      = {eh["update"]: eh["evidence"] for eh in evidence_history}

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    fig.suptitle("Per-Module Lambda Detail + LLM Evidence", fontsize=13, fontweight="bold")
    axes = axes.flatten()

    for idx, name in enumerate(MODULE_NAMES):
        ax    = axes[idx]
        vals  = [lh["lambdas"].get(name, 1.0) for lh in lambda_history]
        color = MODULE_COLORS[name]
        ax.step(lam_updates, vals, where="post", color=color, linewidth=2.5)
        ax.fill_between(lam_updates, vals, step="post", alpha=0.15, color=color)
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_ylim(-0.05, 2.2)
        ax.set_title(f"λ_{name}", fontsize=11, color=color, fontweight="bold")
        ax.set_ylabel("weight"); ax.grid(True, alpha=0.2)

        for upd, val in zip(lam_updates, vals):
            evs = ev_map.get(upd, [])
            if evs:
                short = evs[0][:45] + ("…" if len(evs[0]) > 45 else "")
                ax.annotate(
                    short, xy=(upd, val), xytext=(upd, val + 0.25),
                    fontsize=5.5, color="#555",
                    arrowprops=dict(arrowstyle="-", color="#bbb", lw=0.5),
                    ha="left",
                )

    for ax in axes:
        ax.set_xlabel("Update")

    plt.tight_layout()
    out = os.path.join(logdir, "plots", "lambda_detail.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Visualize an ECMPG training run.")
    parser.add_argument("--logdir",            default="logs/ecmpg_ppo_blinded_cliffwalking")
    parser.add_argument("--gym_env_name",      default="CliffWalking-v1")
    parser.add_argument("--hidden_dim",        type=int, default=64)
    parser.add_argument("--max_rollout_steps", type=int, default=200)
    # Extra kwargs forwarded to gym.make, e.g. --is_slippery true
    parser.add_argument("--is_slippery",       type=lambda x: x.lower() == "true",
                        default=None, help="Pass is_slippery to the environment")
    args = parser.parse_args()

    logdir    = args.logdir
    plots_dir = os.path.join(logdir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    gym_env_kwargs = {}
    if args.is_slippery is not None:
        gym_env_kwargs["is_slippery"] = args.is_slippery

    print(f"Visualizing: {logdir}  |  env: {args.gym_env_name} {gym_env_kwargs or ''}\n")

    # Query env for dimensions (don't store the env object)
    _env      = gym.make(args.gym_env_name, **gym_env_kwargs)
    n_states  = _env.observation_space.n
    n_actions = _env.action_space.n
    _env.close()
    print(f"  {n_states} states, {n_actions} actions")

    # Detect grid layout
    env_layout = detect_env_layout(args.gym_env_name, gym_env_kwargs)
    if env_layout:
        print(f"  Grid layout detected: {env_layout['rows']}×{env_layout['cols']}")
    else:
        print("  No grid layout detected – using fallback visualizations")

    # Load training logs
    with open(f"{logdir}/diagnostics.json")      as f: diagnostics     = json.load(f)
    with open(f"{logdir}/lambda_history.json")   as f: lambda_history  = json.load(f)
    with open(f"{logdir}/evidence_history.json") as f: evidence_history = json.load(f)
    print(f"  {len(diagnostics)} updates | {len(lambda_history)} LLM calls\n")

    print("Plotting training curves…")
    plot_training_curves(logdir, diagnostics, lambda_history)

    print("Plotting lambda detail…")
    plot_lambda_detail(logdir, lambda_history, evidence_history)

    try:
        print("Loading policy checkpoint…")
        policy = _load_policy(logdir, n_states, n_actions, hidden_dim=args.hidden_dim)
        policy_actions = _get_all_actions(policy, n_states)

        print("Plotting policy map…")
        plot_policy_grid(logdir, policy_actions, n_states, env_layout)

        print("Rendering rollout…")
        render_rollout(logdir, policy, args.gym_env_name,
                       n_states, args.max_rollout_steps, env_layout,
                       gym_env_kwargs=gym_env_kwargs)

    except FileNotFoundError as e:
        print(f"  [skip] {e}")

    print(f"\nDone. All outputs in {plots_dir}/")


if __name__ == "__main__":
    main()
