# AlphaMon

AlphaMon is a minimal reinforcement learning project that trains a Deep Q-Network (DQN) agent to battle in Pokemon Showdown using `poke-env`.

## Requirements

- Python 3.10+
- Node.js (for local Pokemon Showdown server)

## Project structure

```text
AlphaMon/
|
|-- README.md
|-- AGENTS.md
|-- requirements.txt
|
|-- showdown_server/
|   |-- (pokemon-showdown repository cloned here)
|
|-- alphamon/
|   |-- __init__.py
|   |-- config.py
|   |-- runtime_utils.py
|   |-- env.py
|   |-- rewards.py
|   |-- state_encoder.py
|   |-- agent.py
|   |-- evaluation_protocol.py
|   |-- train.py
|   |-- eval.py
|
|-- scripts/
|   |-- start_showdown.sh
|   |-- configure_showdown_fast.py
|   |-- benchmark_training.py
|   |-- quick_check.py
```

## Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Setup local Pokemon Showdown

Clone the server into the expected folder:

```bash
git clone https://github.com/smogon/pokemon-showdown.git showdown_server/pokemon-showdown
cd showdown_server/pokemon-showdown
npm install
```

Start the local server:

```bash
node pokemon-showdown start --no-security
```

You can also use:

```bash
bash scripts/start_showdown.sh
```

## Throughput tuning (recommended)

1. Configure Showdown workers:

```bash
python scripts/configure_showdown_fast.py --simulator-workers 8
```

2. Restart the Showdown server.

3. Run multiple envs and less-frequent gradient updates:

```bash
python -m alphamon.train --episodes 1000 --num-envs 12 --train-every 4
```

Notes:

- `num_envs` controls environment parallelism (more envs = more battles in flight).
- `train_every` controls update frequency (higher = faster collection, less learning per step).
- Training logs include `ep/s`, `step/s`, active env count, and env failure rate.

## Run training

Run from the project root (`.../AlphaMon`):

```bash
python -m alphamon.train
```

Common options:

```bash
python -m alphamon.train --episodes 1000
python -m alphamon.train --seed 42
python -m alphamon.train --num-envs 12 --train-every 4
python -m alphamon.train --min-active-envs 4
python -m alphamon.train --max-step-failures-per-env 5
python -m alphamon.train --max-reset-failures-per-env 3
python -m alphamon.train --checkpoint-every 25
python -m alphamon.train --battle-format gen9randombattle
python -m alphamon.train --promotion-eval-episodes 100
python -m alphamon.train --promotion-eval-seeds 11,29,47
python -m alphamon.train --disable-promotion-eval
python -m alphamon.train --artifacts-dir artifacts
python -m alphamon.train --auto-start-server
```

Each run now writes:

- `artifacts/run_YYYYMMDD_HHMMSS/metrics.csv`
- `artifacts/run_YYYYMMDD_HHMMSS/config_effective.json`
- `artifacts/run_YYYYMMDD_HHMMSS/run_summary.json`
- `artifacts/run_YYYYMMDD_HHMMSS/checkpoints/`
- `artifacts/run_YYYYMMDD_HHMMSS/evaluation_report.json` (unless disabled or failed)

## Promotion protocol (best vs final)

By default, training runs a post-training evaluation on `best_policy.pt` and `final_policy.pt`.

- Checkpoints are evaluated on fixed seeds (`promotion_eval_seeds`) and episodes (`promotion_eval_episodes`).
- Promotion rule: `best` is promoted only if it is stable (`win_rate_std <= promotion_max_win_rate_std`) and better than `final` by at least `promotion_min_win_rate_delta`.
- Otherwise, `final` is selected.

You can run protocol evaluation manually:

```bash
python -m alphamon.eval --protocol --run-dir artifacts/run_YYYYMMDD_HHMMSS --episodes 100 --seeds 11,29,47
```

## Run evaluation

Evaluate a single checkpoint (greedy policy):

```bash
python -m alphamon.eval --checkpoint artifacts/run_YYYYMMDD_HHMMSS/checkpoints/final_policy.pt --episodes 200 --seed 42
```

Evaluate the latest checkpoint automatically:

```bash
python -m alphamon.eval --episodes 200
```

## Fixed benchmark protocol

Run the reproducible benchmark protocol (grid + seeds):

```bash
python scripts/benchmark_training.py --episodes 250 --num-envs 4,8,12 --train-every 2,4,8 --seeds 42,43,44 --hidden-dim 128
```

Benchmark outputs:

- `artifacts/benchmark/run_YYYYMMDD_HHMMSS/summary.json`
- `artifacts/benchmark/run_YYYYMMDD_HHMMSS/logs/*.log`

`summary.json` includes per-run rows and per-configuration aggregates (mean/std throughput and win rate).

## Quick sanity checks

Run compile + unit tests:

```bash
python scripts/quick_check.py
```

## Metric definitions

- `episode`: one full battle from start to end.
- `epsilon`: exploration rate for epsilon-greedy action selection.
- `episode_reward`: sum of shaped rewards across one battle.
- `episode_avg_loss`: average TD loss over optimizer updates performed during the episode.
- `running_win_rate`: sliding-window win rate (`print_every` episodes).
- `overall_win_rate`: cumulative win rate from episode 1.
- `throughput_eps`: episodes per second since run start.
- `throughput_steps`: environment steps per second since run start.
- `env_failure_rate`: `(step_failures_total + reset_failures_total) / total_steps`.

## Troubleshooting

### `ModuleNotFoundError: No module named 'alphamon'`

This happens if you run `python -m alphamon.train` outside the project root.

- Wrong: from `showdown_server/` or `showdown_server/pokemon-showdown/`
- Correct: from `AlphaMon/`

### `Could not find a poke-env gym environment player class`

AlphaMon supports both old and new `poke-env` APIs.

If you still see this, reinstall dependencies inside the virtual env:

```bash
pip uninstall -y poke-env
pip install --no-cache-dir -r requirements.txt
```

### NPM audit vulnerabilities in Pokemon Showdown

`npm audit` reports issues in transitive/dev dependencies of Showdown and they are not always fixable without breaking major versions.

For local RL experimentation, this usually does not block running the Showdown server. Prefer:

```bash
npm install
node pokemon-showdown start --no-security
```

Avoid repeatedly forcing `npm audit fix --force` in this repo unless you explicitly want to refactor server dependencies.

## Module responsibilities

- `alphamon/config.py`: training/runtime hyperparameters and stability controls.
- `alphamon/runtime_utils.py`: shared compatibility utilities (reset/step normalization, safe close, valid actions).
- `alphamon/state_encoder.py`: battle-to-vector encoding.
- `alphamon/rewards.py`: reward shaping logic.
- `alphamon/env.py`: `RLPlayer` wrapper around `poke-env` APIs.
- `alphamon/agent.py`: DQN model, replay buffer, epsilon-greedy policy, optimization step.
- `alphamon/evaluation_protocol.py`: multi-seed best/final checkpoint evaluation and promotion.
- `alphamon/train.py`: robust training loop, logging, checkpointing, run summaries.
- `alphamon/eval.py`: single-checkpoint and protocol evaluation entrypoints.
