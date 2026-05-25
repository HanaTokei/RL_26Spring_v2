# SAC v4 Clean Balance-Car Package

This package contains the code and curated artifacts for the `sac_v4_clean`
standing-balance experiment.

## What This Is

`sac_v4_clean` is the clean SAC teacher run for standing balance:

- Environment: `sim_rl.balance_car_env.BalanceCarEnv`
- Dynamics model: `course_linear` A/B from `sim_rl.matlab_linear_model`
- Observation normalization: fixed constants inside `BalanceCarEnv._observe()`
- No `VecNormalize`
- Algorithm: Stable-Baselines3 SAC
- Policy network: `8 -> 256 -> 256 -> 2`
- Training steps: `500000`
- Parallel envs: `4`
- Output model: `runs/sac_v4_clean/model.zip`

## Directory Layout

```text
.
├── requirements.txt
├── sim_rl/
│   ├── balance_car_env.py          # Main Gymnasium environment
│   ├── matlab_linear_model.py      # Course linear A/B model builder
│   ├── train_sb3_v4.py             # SAC/PPO/TD3 training entrypoint
│   ├── eval_sb3.py                 # Legacy evaluator; see note below
│   ├── collect_demos.py            # LQR/SAC demo collection
│   ├── train_bc.py                 # Basic BC training
│   ├── train_bc_stand_8x8.py       # 8 -> 8 -> 8 -> 2 stand BC student
│   └── train_bc_action_norm.py     # BC with normalized actions
├── runs/sac_v4_clean/
│   ├── env_params.json
│   ├── model.zip
│   ├── sac_training_log.csv
│   ├── train.log
│   ├── demos_*.npz
│   ├── bc_*.pt
│   └── bc_*.json
└── docs/
    └── 实验记录.md
```

Large intermediate checkpoints and TensorBoard event directories were not
copied into this package. The original checkpoint directory was about 4.1 GB.

## Install

```bash
pip install -r requirements.txt
```

## Reproduce Training

From this package root:

```bash
python sim_rl/train_sb3_v4.py \
  --algo sac \
  --steps 500000 \
  --logdir runs/sac_v4_clean_retrain \
  --seed 0 \
  --n-envs 4 \
  --obs-noise 0.0 \
  --net-arch 256 256 \
  --device cuda
```

Use `--device cpu` if CUDA is unavailable.

## Important Evaluation Note

The `sac_v4_clean` model was trained without `VecNormalize`. The environment
already normalizes observations manually in `BalanceCarEnv._observe()`.

Do not evaluate this model with a newly created `VecNormalize` wrapper. The
legacy `sim_rl/eval_sb3.py` currently wraps the environment with `VecNormalize`
when `--vecnormalize-path` is omitted, so it is not the best evaluator for this
clean model unless adjusted.

Minimal direct evaluation pattern:

```python
from stable_baselines3 import SAC
from sim_rl.balance_car_env import BalanceCarEnv, BalanceCarParams

params = BalanceCarParams(obs_noise_std=0.0, max_time_s=30.0, u_max=200.0)
env = BalanceCarEnv(params=params, seed=0)
model = SAC.load("runs/sac_v4_clean/model.zip")

obs, _ = env.reset(seed=0)
for step in range(3000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

print("steps", step + 1)
```

## Demo Collection

Collect SAC teacher demonstrations:

```bash
python sim_rl/collect_demos.py \
  --teacher sac \
  --model runs/sac_v4_clean/model.zip \
  --output runs/sac_v4_clean/demos_sac_new.npz \
  --n-episodes 500 \
  --max-steps 1000 \
  --seed 0
```

Collect LQR demonstrations:

```bash
python sim_rl/collect_demos.py \
  --teacher lqr \
  --output runs/sac_v4_clean/demos_lqr_new.npz \
  --n-episodes 500 \
  --max-steps 1000 \
  --seed 0
```

## BC Student Training

Train the small stand student (`8 -> 8 -> 8 -> 2`):

```bash
python sim_rl/train_bc_stand_8x8.py \
  --demos runs/sac_v4_clean/demos_sac_v4_clean.npz \
  --output runs/sac_v4_clean/bc_sac_stand_8x8_new.pt \
  --epochs 500 \
  --batch-size 1024 \
  --lr 1e-3 \
  --eval-episodes 100 \
  --device cuda
```

Use `--device cpu` if CUDA is unavailable.

## Curated Artifacts

Key files included for git tracking:

- `runs/sac_v4_clean/model.zip`: trained SAC teacher.
- `runs/sac_v4_clean/env_params.json`: environment configuration from the run.
- `runs/sac_v4_clean/sac_training_log.csv`: exported TensorBoard scalar data.
- `runs/sac_v4_clean/train.log`: training console log.
- `runs/sac_v4_clean/demos_sac_v4_clean.npz`: SAC teacher demos used for BC.
- `runs/sac_v4_clean/bc_sac_tiny8x8x8_v4_ep500.pt`: small BC student from the experiment record.
- `runs/sac_v4_clean/bc_sac_stand_8x8_norm_ep500.pt`: action-normalized 8x8 stand student checkpoint.

## Known Result Summary

From the experiment record:

- SAC teacher standing eval: average about `2704 / 3000` steps, with `9/10`
  seeds reaching 3000 steps.
- SAC v4 clean 100-episode eval at 1000-step horizon: average about `952.1`,
  with `95/100` episodes reaching 1000 steps.
- BC `8 -> 8 -> 8 -> 2` trained for 500 epochs from SAC v4 demos: average about
  `882.8 / 1000`, with `85/100` episodes reaching 1000 steps.
