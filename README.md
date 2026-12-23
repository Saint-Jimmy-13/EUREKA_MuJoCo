# EUREKA on MuJoCo: Evolutionary LLM Reward Design with PPO

An independent, from-scratch implementation and empirical study of **EUREKA** (*Human-Level Reward Design via Coding Large Language Models*, Ma et al., ICLR 2024) adapted from Isaac Gym to **Gymnasium MuJoCo** environments using **PPO**.

## Overview

Designing dense reward functions in reinforcement learning is notoriously brittle and time-consuming. Following EUREKA (Algorithm 1), this project automates reward engineering using three core components:

1. **Environment as Context:** Provide the stripped MuJoCo environment specification (observation/action semantics without the default reward code) and a natural-language task description to a coding LLM.
2. **Evolutionary Search:** Sample $K$ candidate Python reward functions per iteration, train each candidate with a fixed PPO budget, and select the highest-scoring candidate using an unmodified ground-truth task fitness function $F$.
3. **Reward Reflection:** Track intermediate training statistics of each reward component, episode lengths, and $F$ across checkpoints, summarize them into textual feedback, and feed them back to the LLM to iteratively refine the reward code.

## Tasks & Experimental Setup

| Parameter | Configuration |
| :--- | :--- |
| **Tasks (MuJoCo v5)** | `Hopper-v5` (MuJoCo), `LunarLander-v3` (Box2D) |
| **RL Algorithm** | PPO (Stable-Baselines3, vectorized envs + `VecNormalize`) |
| **PPO Budget per Candidate** | `TBD` timesteps (fixed across all candidates and baselines) |
| **EUREKA Search Budget** | $N =$ `TBD` iterations × $K =$ `TBD` candidates/iteration |
| **LLM Backbone** | `TBD` (e.g., GPT-4o / Gemini / local model) |
| **Baselines** | Default MuJoCo reward (`Human`) and fitness-only reward (`Sparse`) |
| **Evaluation Metric** | Ground-truth task fitness $F$ & Human Normalized Score (multi-seed) |

## Repository Structure

```text
.
├── configs/                 # Task, PPO, and EUREKA YAML configurations
├── env_contexts/            # Stripped environment specifications provided to the LLM
├── prompts/                 # System, reward reflection, and formatting prompt templates
├── src/
│   └── eureka_mujoco/
│       ├── envs/            # Custom RewardWrapper, fitness functions, and code validator
│       ├── rl/              # PPO training loop, checkpoint callback, and evaluation
│       ├── llm/             # LLM API client and code-block extraction utilities
│       └── eureka/          # Evolutionary search loop and reward reflection formatter
├── scripts/                 # CLI entry points for baselines, EUREKA runs, and plotting
├── tests/                   # Unit tests (validator, fitness functions, parsers)
├── results/                 # Tracked summary tables and figures for analysis
└── runs/                    # Generated reward functions, logs, and checkpoints (git-ignored)
```

## Setup

### 1. Environment Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 2. API Key Configuration
Copy `.env.example` to `.env` and add your LLM provider API key:
```bash
cp .env.example .env
# Edit .env and set your API key (never commit .env!)
```

## Usage

*(Commands will be finalized as each module is implemented.)*

```bash
# Run Human / Sparse PPO baselines
python scripts/run_baseline.py --config configs/<task>.yaml --mode human

# Run EUREKA evolutionary reward search
python scripts/run_eureka.py --config configs/<task>.yaml
```

## Results

*(To be populated with multi-seed final evaluation tables, evolution curves, and generated reward analysis.)*

## Reference

- Ma, Y. J., Liang, W., Wang, G., Huang, D.-A., Bastani, O., Jayaraman, D., Zhu, Y., Fan, L., & Anandkumar, A. (2024). *Eureka: Human-Level Reward Design via Coding Large Language Models*. ICLR 2024. [Project Page](https://eureka-research.github.io/) | [arXiv:2310.12931](https://arxiv.org/abs/2310.12931)