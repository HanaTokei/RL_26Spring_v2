# SAC v4 Clean 平衡车实验包

这个仓库整理了 `sac_v4_clean` 站立平衡实验相关的核心代码、训练产物和复现实验所需文件。

## 实验内容

`sac_v4_clean` 是当前较稳定的 SAC 站立 teacher 模型，对应配置如下：

- 环境：`sim_rl.balance_car_env.BalanceCarEnv`
- 动力学模型：`sim_rl.matlab_linear_model` 中的 `course_linear` A/B 矩阵
- 观测归一化：在 `BalanceCarEnv._observe()` 中使用固定常数手动归一化
- 不使用 `VecNormalize`
- 算法：Stable-Baselines3 SAC
- 策略网络：`8 -> 256 -> 256 -> 2`
- 训练步数：`500000`
- 并行环境数：`4`
- 最终模型：`runs/sac_v4_clean/model.zip`

这组实验主要用于课程汇报中的 SAC Teacher 站立能力对比，并作为后续 BC 小网络蒸馏的数据来源。

## 目录结构

```text
.
├── requirements.txt
├── sim_rl/
│   ├── balance_car_env.py          # 主 Gymnasium 环境
│   ├── matlab_linear_model.py      # 课程线性模型 A/B 矩阵构造
│   ├── train_sb3_v4.py             # SAC/PPO/TD3 训练入口
│   ├── eval_sb3.py                 # 旧版评估脚本，使用时注意 VecNormalize 问题
│   ├── collect_demos.py            # LQR/SAC teacher 数据采集
│   ├── train_bc.py                 # 基础 BC 训练脚本
│   ├── train_bc_stand_8x8.py       # 8 -> 8 -> 8 -> 2 站立 BC student
│   └── train_bc_action_norm.py     # action 归一化版本 BC 训练脚本
├── runs/sac_v4_clean/
│   ├── env_params.json             # 本次实验环境参数
│   ├── model.zip                   # SAC teacher 模型
│   ├── sac_training_log.csv        # TensorBoard scalar 导出的 CSV
│   ├── train.log                   # 训练日志
│   ├── demos_*.npz                 # teacher demonstrations
│   ├── bc_*.pt                     # BC student 模型
│   └── bc_*.json                   # BC 训练结果和元信息
└── docs/
    └── 实验记录.md
```

没有打包大型中间 checkpoint 和 TensorBoard event 目录。原始 `runs/sac_v4_clean/checkpoints/` 大约 4.1 GB，不适合直接放入 git。本仓库保留最终模型、训练日志、CSV 和轻量 demo/BC 产物。

## 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖包括：

- `gymnasium`
- `stable-baselines3`
- `torch`
- `numpy`
- `scipy`
- `tensorboard`

## 复现 SAC 训练

在仓库根目录下运行：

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

如果没有 CUDA，可以改成：

```bash
--device cpu
```

原始 `sac_v4_clean` 对应的关键环境参数保存在：

```text
runs/sac_v4_clean/env_params.json
```

其中最关键的是：

```text
model = course_linear
obs_noise_std = 0.0
use_speed_pi = false
v_target = 0.0
v_target_random = false
max_time_s = 10.0
u_max = 200.0
```

因此该模型是纯站立任务模型，不是直行模型。

## 评估注意事项

`sac_v4_clean` 训练时没有使用 `VecNormalize`。环境已经在 `_observe()` 内部做了固定尺度归一化：

```text
theta_L / 10
theta_R / 10
theta_L_dot / 10
theta_R_dot / 10
theta_1 / 0.8
theta_dot_1 / 10
theta_2 / 1
theta_dot_2 / 10
```

因此评估时不要再额外套一个新的 `VecNormalize`，否则观测分布会和训练时不一致。

当前仓库里的 `sim_rl/eval_sb3.py` 是旧版通用评估脚本。如果不传 `--vecnormalize-path`，它会默认创建新的 `VecNormalize`，因此不建议直接用于 `sac_v4_clean` 的 clean 模型评估，除非先修改这部分逻辑。

推荐使用下面这种直接评估方式：

```python
from stable_baselines3 import SAC
from sim_rl.balance_car_env import BalanceCarEnv, BalanceCarParams

params = BalanceCarParams(
    obs_noise_std=0.0,
    max_time_s=30.0,
    u_max=200.0,
)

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

## 采集 Demonstrations

### 采集 SAC teacher 数据

```bash
python sim_rl/collect_demos.py \
  --teacher sac \
  --model runs/sac_v4_clean/model.zip \
  --output runs/sac_v4_clean/demos_sac_new.npz \
  --n-episodes 500 \
  --max-steps 1000 \
  --seed 0
```

输出的 `.npz` 文件主要包含：

```text
states   # 每一步的 8 维归一化观测
actions  # SAC teacher 输出的 2 维动作
```

### 采集 LQR 数据

```bash
python sim_rl/collect_demos.py \
  --teacher lqr \
  --output runs/sac_v4_clean/demos_lqr_new.npz \
  --n-episodes 500 \
  --max-steps 1000 \
  --seed 0
```

LQR 数据主要用于基线对比和早期 BC 实验。

## BC 小网络训练

训练 `8 -> 8 -> 8 -> 2` 的站立 BC student：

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

如果没有 CUDA，可以改成：

```bash
--device cpu
```

BC 训练逻辑是监督学习：

```text
输入：SAC teacher 采集到的 state
目标：模仿 SAC teacher 在该 state 下输出的 action
loss：MSE(student_action, teacher_action)
```

即：

```text
SAC Teacher: 8 -> 256 -> 256 -> 2
        ↓ 采集 demonstrations
BC Student: 8 -> 8 -> 8 -> 2
```

## 关键产物说明

本仓库保留的核心产物如下：

- `runs/sac_v4_clean/model.zip`
  - 训练好的 SAC teacher 模型。

- `runs/sac_v4_clean/env_params.json`
  - 该模型训练时的环境参数。

- `runs/sac_v4_clean/sac_training_log.csv`
  - 从 TensorBoard scalar 导出的训练曲线数据，适合画图和汇报。

- `runs/sac_v4_clean/train.log`
  - 原始训练控制台日志。

- `runs/sac_v4_clean/demos_sac_v4_clean.npz`
  - 用 `sac_v4_clean/model.zip` 采集的 SAC teacher demonstrations。
  - 主要用于训练 BC student。

- `runs/sac_v4_clean/bc_sac_tiny8x8x8_v4_ep500.pt`
  - 实验记录中的小网络 BC student，结构为 `8 -> 8 -> 8 -> 2`。

- `runs/sac_v4_clean/bc_sac_stand_8x8_norm_ep500.pt`
  - action 归一化版本的 `8 -> 8 -> 8 -> 2` 站立 BC student。

## 已知实验结果

根据实验记录：

- SAC Teacher 站立评估：
  - 10 个 seed 中 9 个达到 3000 步。
  - 平均约 `2704 / 3000` 步。

- SAC v4 clean 在 100 个 episode、1000 步上限下评估：
  - 平均约 `952.1` 步。
  - `95 / 100` 个 episode 达到 1000 步。

- BC `8 -> 8 -> 8 -> 2` 使用 SAC v4 demos 训练 500 epochs：
  - 平均约 `882.8 / 1000` 步。
  - `85 / 100` 个 episode 达到 1000 步。

## 和其他实验的关系

这个仓库只整理 `sac_v4_clean` 站立任务相关内容。

不包含以下直行和 TiltDrive 实验主线：

- `train_ppo_tiltdrive_v*.py`
- `balance_car_tiltdrive_env.py`
- `train_sb3_speed.py`
- `train_sb3_curriculum.py`
- `sac_v4_clean_straight`

这些属于后续直行任务探索，不是 `sac_v4_clean` 站立 teacher 的核心复现链路。

## 当前结论

`sac_v4_clean` 是当前最干净、最稳定的 SAC 站立 teacher：

```text
train_sb3_v4.py
  -> BalanceCarEnv / BalanceCarParams
    -> matlab_linear_model.py 构造 course_linear A/B
    -> _observe() 固定尺度归一化
    -> _compute_reward() 站立奖励
  -> Stable-Baselines3 SAC 256x256
  -> runs/sac_v4_clean/model.zip
```

它不是直行模型，不使用 speed PI，也不依赖 VecNormalize。
