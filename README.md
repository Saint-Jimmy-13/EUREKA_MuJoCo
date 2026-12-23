# EUREKA on Gymnasium: Evolutionary LLM Reward Design with PPO

An independent, from-scratch implementation and empirical study of **EUREKA** (*Human-Level Reward Design via Coding Large Language Models*, Ma et al., ICLR 2024) adapted to **Gymnasium** (**MuJoCo** & **Box2D**) environments using **PPO** and **Gemini**.

## Overview

Following EUREKA (Algorithm 1), this project automates reward function design through three components:

1. **Environment as Context:** Provide the stripped environment specification (observation/action semantics with all default reward code removed) and task description to a coding LLM.
2. **Evolutionary Search:** Sample $K = 4$ candidate Python reward functions per iteration over $N = 4$ iterations, train each candidate under a fixed PPO budget, and select the best candidate using an unmodified ground-truth fitness function $F$.
3. **Reward Reflection:** Track each reward component, episode length, and fitness $F$ across 10 checkpoints during training, summarize them into textual feedback, and feed them back to the LLM for targeted refinement.

## Experimental Protocol

| Parameter | Configuration |
| :--- | :--- |
| **Tasks** | `Hopper-v5` (MuJoCo), `LunarLander-v3` (Box2D) |
| **RL Algorithm** | PPO (Stable-Baselines3, vectorized envs + `VecNormalize`) |
| **PPO Budget per Candidate** | `400,000` timesteps (fixed across all candidates and baselines) |
| **EUREKA Search Budget** | $N = 4$ iterations × $K = 4$ candidates/iteration |
| **LLM Backbone** | Gemini Flash (via Google AI Studio; model ID set in `configs/*.yaml`) |
| **Baselines & Ablation** | `Human` (default reward), `Sparse` (unshaped task reward), and optional *No Reflection* ablation |
| **Multi-Seed Protocol** | 3 independent EUREKA runs per task — Seeds: Christian `0`, Vincenzo `1`, Valerio `2` |

## Team Roles & Ownership

| Member | Focus | Primary Folders | Report & Theory |
| :--- | :--- | :--- | :--- |
| **Christian** | RL, fitness, PPO training, Human & Sparse baselines | `src/eureka_mujoco/envs/`, `src/eureka_mujoco/rl/`, `configs/`, `scripts/run_baseline.py` | Setup & baselines; Policy Gradient, GAE, PPO |
| **Vincenzo** | Gemini API, prompts, env contexts, EUREKA loop | `src/eureka_mujoco/llm/`, `src/eureka_mujoco/eureka/`, `prompts/`, `env_contexts/` | Method; Evolutionary search, differences from paper |
| **Valerio** | Reward validation, tests, plots, ablation & analysis | `src/eureka_mujoco/envs/validator.py`, `scripts/` (plotting), `results/`, `tests/` | Results & reward analysis; Reward shaping, sparse rewards, reward hacking |

## Shared Contracts (Do Not Modify Without Team Agreement)

1. **Generated Reward Function Signature:**
   ```python
   reward_fn(obs, action, next_obs, terminated) -> tuple[float, dict[str, float]]
   # Returns: (total_reward, {"term_name": float_value, ...})
   ```
2. **Training Entry Point Signature:**
   ```python
   train(task, reward_fn, seed) -> tuple[float, dict]
   # Returns: (max_fitness, stats)
   # stats includes: max_fitness, final_fitness, fitness_trajectory (len 10),
   #                 ep_length_trajectory (len 10), reward_components (per-term values/max/mean/min),
   #                 checkpoints, elapsed_seconds
   ```

## Repository Structure

```text
.
├── configs/                 # Task, PPO, and EUREKA YAML configurations
├── env_contexts/            # Stripped environment specifications provided to the LLM
├── prompts/                 # System, reward reflection, and formatting prompt templates
├── src/
│   └── eureka_mujoco/
│       ├── envs/            # Fitness metrics, env builders, custom reward wrapper, validator
│       ├── rl/              # PPO training loop, checkpoint callback, evaluation
│       ├── llm/             # Gemini API client and code-block extraction utilities
│       └── eureka/          # Evolutionary search loop and reward reflection formatter
├── scripts/                 # CLI entry points (baselines, EUREKA search, plotting)
├── tests/                   # Unit tests (validator, fitness functions, parsers)
├── results/                 # Tracked summary tables and figures
└── runs/                    # Local experiment outputs, logs, and checkpoints (git-ignored)
```

## Setup

### 1. Clone & Create Virtual Environment
```bash
git clone git@github.com:Saint-Jimmy-13/EUREKA_MuJoCo.git
cd EUREKA_MuJoCo
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies
Install build helpers first so `box2d-py` compiles cleanly without pip build-isolation errors:
```bash
pip install --upgrade pip setuptools wheel swig
pip install --no-build-isolation -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```
*(On Ubuntu/Debian, if `box2d-py` fails to compile, ensure `g++` and `python3-dev` are installed: `sudo apt install build-essential python3-dev swig`.)*

### 3. Verify Installation
```bash
python -c "import gymnasium as g, stable_baselines3; g.make('LunarLander-v3'); g.make('Hopper-v5'); print('ok')"
```

### 4. Configure Gemini API Key
Create an API key on [Google AI Studio](https://aistudio.google.com/), then copy `.env.example` to `.env`:
```bash
cp .env.example .env
# Edit .env and paste your GEMINI_API_KEY (NEVER commit .env!)
```

## Git Workflow

- Never push feature work directly to `main`.
- Create a personal branch (`git checkout -b <name>/<feature>`), commit cleanly, push, and open a Pull Request for review by another teammate before merging into `main`.

## Usage

```bash
# Run Human / Sparse PPO baselines
python scripts/run_baseline.py --config configs/hopper.yaml --mode human --seed 0
python scripts/run_baseline.py --config configs/lunar_lander.yaml --mode sparse --seed 0

# Run EUREKA evolutionary reward search (once integrated)
python scripts/run_eureka.py --config configs/lunar_lander.yaml --seed 0
```

## Results

*(To be populated with multi-seed baseline and EUREKA tables, evolution curves, and reward analysis.)*

## Reference

- Ma, Y. J., Liang, W., Wang, G., Huang, D.-A., Bastani, O., Jayaraman, D., Zhu, Y., Fan, L., & Anandkumar, A. (2024). *Eureka: Human-Level Reward Design via Coding Large Language Models*. ICLR 2024. [Project Page](https://eureka-research.github.io/) | [arXiv:2310.12931](https://arxiv.org/abs/2310.12931)