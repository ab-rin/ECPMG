# Prompted Policy Search: Reinforcement Learning through Linguistic and Numerical Reasoning in LLMs


This repo serves as the code base for Prompted Policy Search (ProPS and ProPS<sup>+</sup>). The project website is [here](https://props-llm.github.io/).

<p align="center">
<img src = "static/banner.gif" width ="800" />
</p>

## Key Takeaways
In this paper, we demonstrate that:
1. LLMs can perform numerical optimization for Reinforcement Learning (RL) tasks.
2. LLMs can incorporate semantics signals, (e.g., goals, domain knowledge, ...), leading to more informed exploraton and sample-efficient learning.
3. Our proposed ProPS outperforms all baselines on 8 out of 15 Gymnasium tasks.


# Getting Started

## 1. Install dependencies

```bash
cd props-llm-main
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install anthropic google-generativeai pygame
pip install -e envs/gym-maze-master
pip install -e envs/gym-navigation-main
```

## 2. Add your DeepSeek API key

```bash
cp .env.example .env
```

Edit `.env` and paste your key from [DeepSeek Platform](https://platform.deepseek.com/api_keys):

```
DEEPSEEK_API_KEY=sk-...
```

## 3. Start training (FrozenLake example)

```bash
source .venv/bin/activate
python main.py
```

This runs the default config `configs/frozenlake/frozenlake_props.yaml` using the `deepseek-chat` model.

To use a different config:

```bash
python main.py --config configs/frozenlake/frozenlake_propsp.yaml
```

Logs are written to `logs/frozenlake_props/`.

## Install RL Tasks

- The RL tasks are based on gymnasium. Please install according to `https://github.com/Farama-Foundation/Gymnasium`
- There are 2 customized environments in the folders `./envs/gym-maze-master` and `./envs/gym-navigation-main`. If you want to train the maze or navigation agent, please pip install the packages.

## Other LLM providers (optional)

Configs can also use OpenAI, Google Gemini, or Anthropic models by setting `llm_model_name` in a YAML config and exporting the matching API key (`OPENAI_API_KEY`, `GEMINI_API_KEY`, or `ANTHROPIC_API_KEY`).

## Start Training
In order to run an experiment, please run `python main.py --config <configuration_file>`.
