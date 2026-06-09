# ECPMG: LLM Lock-Veto PPO

This repository contains the final course-project implementation for an LLM-assisted PPO controller. The main algorithm is **LLM lock-veto PPO**: PPO learns normally with epsilon exploration and auxiliary bonuses, then a bounded DeepSeek audit is called only near the exploration-to-exploitation transition. The LLM does not act as a policy and does not directly choose environment actions.

The repository is based on the original ProPS codebase, but this branch is focused on the ECPMG PPO experiments described in the final presentation/report.

## What Is Included

- Final PPO runner: `runner/ecmpg_ppo_prior_runner.py`
- Blinded MDP diagnostics: `agent/policy/blind_mdp_summary.py`
- Anonymous state/action blinding utilities: `agent/policy/blinder.py`
- DeepSeek/OpenAI-compatible LLM client: `agent/policy/llm_local_policy_prior.py`
- Final lock-veto experiment configs: `configs/experiments/llm_lock_veto_search/`
- Entry point: `main.py`

## Algorithm Summary

The lock-veto controller follows this loop:

1. Run PPO rollouts with epsilon exploration.
2. Track recent returns, episode lengths, state visits, and blinded transition statistics.
3. When the recent mean return crosses the configured lock threshold, build a blinded summary.
4. Ask the LLM for a bounded audit with phase, confidence, and auxiliary multipliers.
5. If the LLM confidently says the agent should recover/defer/open exploration, veto the lock temporarily.
6. Otherwise permanently lock into exploit-style auxiliary weights for the rest of the run.

The applied multipliers affect PPO knobs, not actions:

```python
epsilon_t *= aux_weights["epsilon_multiplier"]
entropy_coef_t *= aux_weights["entropy_multiplier"]
intrinsic_beta_t = intrinsic_beta * aux_weights["intrinsic_beta_multiplier"]
shaping_beta_t *= aux_weights["shaping_beta_multiplier"]
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e envs/gym-maze-master
pip install -e envs/gym-navigation-main
```

Create a local environment file:

```bash
cp .env.example .env
```

Then edit `.env`:

```bash
DEEPSEEK_API_KEY=your_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_TIMEOUT_SECONDS=45
```

## Run Final Lock-Veto Experiments

Run one configuration:

```bash
python main.py --config configs/experiments/llm_lock_veto_search/mountain_veto_aggr_seed1.yaml
```

Run the final lock-veto search set:

```bash
bash configs/experiments/llm_lock_veto_search/run_parallel.sh
```

The final configs are:

```text
configs/experiments/llm_lock_veto_search/mountain_veto_aggr_seed1.yaml
configs/experiments/llm_lock_veto_search/mountain_veto_hard_seed1.yaml
configs/experiments/llm_lock_veto_search/cliff_veto_harder_seed2.yaml
configs/experiments/llm_lock_veto_search/cliff_veto_early_seed2.yaml
```

## Relation To Baselines

The main baseline for the final project is PPO with epsilon exploration. The lock-veto method compares against PPO-style training by adding a single bounded LLM audit at the candidate lock point, rather than using the LLM as a persistent policy or reward model.
