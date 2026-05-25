"""
Behavior Cloning (BC) for residual RL.

Strategy:
- Collect LQR demonstrations (safe, always stable)
- Train small network (8->16->16->2 or 8->2 linear) to mimic LQR
- Delta = network(state) - LQR_action(state)
- But simpler: train network to output LQR action directly (BC)
- Deploy: u = clamp(network(state), u_lqr - 30, u_lqr + 30)

Usage:
    python collect_demos.py --teacher lqr --n-episodes 500 --output demos_lqr.npz
    python collect_demos.py --teacher sac --model runs/sac_v3/model.zip --n-episodes 500 --output demos_sac.npz
    python train_bc.py --demos demos_lqr.npz --arch tiny --epochs 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class ResidualNet(nn.Module):
    """Small MLP for BC: 8 -> hidden[0] -> hidden[1] -> 2 or 8 -> 2"""

    def __init__(self, hidden=[16, 16]):
        super().__init__()
        layers = []
        prev = 8
        for h in hidden:
            layers.extend([
                nn.Linear(prev, h),
                nn.ReLU(),
            ])
            prev = h
        layers.append(nn.Linear(prev, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def mse_loss(pred, target):
    return ((pred - target) ** 2).mean()


def train_bc(demos_path, arch, epochs, batch_size, lr, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(demos_path)
    states = data["states"]
    actions = data["actions"]
    print(f"Loaded {len(states)} demos: state={states.shape}, action={actions.shape}")

    # Dataset
    X = torch.FloatTensor(states)
    Y = torch.FloatTensor(actions)
    dataset = TensorDataset(X, Y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Model
    if arch == "linear":
        model = ResidualNet(hidden=[])
    else:
        model = ResidualNet(hidden=[16, 16])

    print(f"Architecture: 8 -> {arch}")
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Training
    losses = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_X, batch_Y in loader:
            pred = model(batch_X)
            loss = mse_loss(pred, batch_Y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        losses.append(avg_loss)
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}")

    return model, losses


def eval_model(model, env_params, seed=42, max_steps=3000):
    """Eval model in simulation."""
    from sim_rl.balance_car_env import BalanceCarEnv, BalanceCarParams
    from stable_baselines3 import SAC

    env = BalanceCarEnv(params=env_params, seed=seed)
    model.eval()

    obs, _ = env.reset()
    resets = 0
    steps = 0

    with torch.no_grad():
        for _ in range(max_steps):
            x = torch.FloatTensor(obs).unsqueeze(0)
            action = model(x).squeeze(0).numpy()
            action = np.clip(action, -200.0, 200.0)
            obs, reward, term, trunc, info = env.step(action)
            steps += 1
            if term or trunc:
                resets += 1
                obs, _ = env.reset()

    return steps, resets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demos", required=True, help="Path to .npz demo file")
    parser.add_argument("--arch", choices=["linear", "tiny"], default="tiny")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=str, default="bc_model.pt")
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args()

    model, losses = train_bc(
        demos_path=args.demos,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )

    # Save
    torch.save(model.state_dict(), args.output)
    print(f"Model saved to {args.output}")

    # Eval
    if args.eval:
        from sim_rl.balance_car_env import BalanceCarEnv, BalanceCarParams
        env_params = BalanceCarParams(obs_noise_std=0.05, actuator_alpha=0.5, max_time_s=10.0)
        steps, resets = eval_model(model, env_params, seed=42)
        print(f"Eval: {steps}/3000 steps, {resets} resets")


if __name__ == "__main__":
    main()